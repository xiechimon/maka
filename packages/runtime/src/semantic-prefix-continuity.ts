/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

import type {
  ModelCallAttempt,
  PreparedRequestObservation,
  PreparedRequestObservationSegment,
} from '@maka/core/model-call-attempt';
import { decodeModelCallAttempt } from '@maka/core/model-call-attempt';
import { isSessionInlineRun, type AgentRunEvent } from '@maka/core/agent-run';

export type SemanticPrefixContinuity =
  | {
      status: 'no_predecessor' | 'unavailable';
      previousSegmentCount: number;
      preservedSegmentCount: number;
    }
  | {
      status: 'preserved';
      previousSegmentCount: number;
      preservedSegmentCount: number;
    }
  | {
      status: 'unknown';
      previousSegmentCount: number;
      preservedSegmentCount: number;
    }
  | {
      status: 'diverged';
      previousSegmentCount: number;
      preservedSegmentCount: number;
      firstDivergentSegment: SemanticPrefixSegmentRef;
    };

export type SemanticPrefixSegmentRef = Pick<
  PreparedRequestObservationSegment,
  'kind' | 'index' | 'role' | 'label'
>;

export type SemanticPrefixPredecessor =
  | { kind: 'none' }
  | { kind: 'unavailable' }
  | {
      kind: 'observation';
      observation: PreparedRequestObservation;
    };

export type AttemptSemanticPrefixPredecessor =
  | { kind: 'none' }
  | { kind: 'unavailable' }
  | { kind: 'attempt'; attempt: ModelCallAttempt };

export interface RequestPrefixLineageStore {
  listSessionRuns(sessionId: string): Promise<
    readonly {
      runId: string;
      turnId: string;
      parentRunId?: string;
      continuationSource?: unknown;
      agentId?: string;
    }[]
  >;
  readEvents(sessionId: string, runId: string): Promise<readonly AgentRunEvent[]>;
  readRootTurnAdmission?(
    sessionId: string,
    turnId: string,
  ): Promise<{ runId: string; previousRootTurnId: string | null } | undefined>;
}

export interface RequestPrefixRunLineage {
  parentRunId?: string;
  parentTurnId?: string;
  retriedFromTurnId?: string;
  regeneratedFromTurnId?: string;
  branchOfTurnId?: string;
}

/** Selects one causal predecessor without consulting append order or wall time. */
export async function resolveRequestPrefixPredecessor(input: {
  current: ModelCallAttempt;
  lineage: RequestPrefixRunLineage;
  store: RequestPrefixLineageStore;
}): Promise<AttemptSemanticPrefixPredecessor> {
  const { current, lineage, store } = input;
  if (current.callKind !== 'main') return { kind: 'unavailable' };

  const sameRunAttempts = await readCanonicalMainAttempts(store, current.sessionId, current.runId);
  if (current.attempt > 0) {
    return uniqueAttempt(
      sameRunAttempts.filter(
        (candidate) =>
          candidate.turnId === current.turnId &&
          candidate.logicalCallId === current.logicalCallId &&
          candidate.attempt === current.attempt - 1,
      ),
    );
  }
  if (current.step > 0) {
    return latestPhysicalAttempt(
      sameRunAttempts.filter(
        (candidate) => candidate.turnId === current.turnId && candidate.step === current.step - 1,
      ),
    );
  }

  if (lineage.parentRunId) {
    return latestPhysicalAttempt(
      await readCanonicalMainAttempts(store, current.sessionId, lineage.parentRunId),
    );
  }
  const explicitSourceTurnId =
    lineage.retriedFromTurnId ??
    lineage.regeneratedFromTurnId ??
    lineage.branchOfTurnId ??
    lineage.parentTurnId;
  let predecessorTurnId = explicitSourceTurnId;
  if (!predecessorTurnId) {
    const admission = await store.readRootTurnAdmission?.(current.sessionId, current.turnId);
    if (!admission) return { kind: 'unavailable' };
    if (admission.previousRootTurnId === null) return { kind: 'none' };
    predecessorTurnId = admission.previousRootTurnId;
  }

  const sourceRuns = (await store.listSessionRuns(current.sessionId)).filter(
    (run) => run.turnId === predecessorTurnId && isSessionInlineRun(run),
  );
  const tip = uniqueDurableRunTip(sourceRuns);
  if (!tip) return { kind: 'unavailable' };
  return latestPhysicalAttempt(
    await readCanonicalMainAttempts(store, current.sessionId, tip.runId),
  );
}

/**
 * Derives the projection from canonical attempts without crossing a request
 * domain boundary. The predecessor has already been selected by durable
 * lineage; this function deliberately has no fallback selection of its own.
 */
export function deriveAttemptSemanticPrefixContinuity(
  current: ModelCallAttempt,
  predecessor: AttemptSemanticPrefixPredecessor,
): SemanticPrefixContinuity {
  if (predecessor.kind === 'none') {
    return { status: 'no_predecessor', previousSegmentCount: 0, preservedSegmentCount: 0 };
  }
  if (
    predecessor.kind === 'unavailable' ||
    current.callKind !== 'main' ||
    !current.requestObservation
  ) {
    return unavailableContinuity();
  }
  const previous = predecessor.attempt;
  if (
    previous.callKind !== 'main' ||
    !previous.requestObservation ||
    !sameRequestDomain(current, previous)
  ) {
    return unavailableContinuity();
  }
  return deriveSemanticPrefixContinuity({
    current: current.requestObservation,
    predecessor: { kind: 'observation', observation: previous.requestObservation },
  });
}

export function deriveSemanticPrefixContinuity(input: {
  current: PreparedRequestObservation;
  predecessor: SemanticPrefixPredecessor;
}): SemanticPrefixContinuity {
  if (input.predecessor.kind === 'none') {
    return { status: 'no_predecessor', previousSegmentCount: 0, preservedSegmentCount: 0 };
  }
  if (input.predecessor.kind === 'unavailable') {
    return { status: 'unavailable', previousSegmentCount: 0, preservedSegmentCount: 0 };
  }
  const previous = comparableSegments(input.predecessor.observation);
  const current = comparableSegments(input.current);
  const previousSegmentCount = countRepresentedSegments(previous);
  let firstDivergence = -1;
  let firstOpaque = -1;
  for (let index = 0; index < previous.length; index += 1) {
    const before = previous[index];
    const after = current[index];
    if (!after || !sameSegmentIdentity(before!, after)) {
      firstDivergence = index;
      break;
    }
    if (before?.comparison === 'opaque' || after?.comparison === 'opaque') {
      firstOpaque = index;
      break;
    }
    if (before && after?.digest !== before.digest) {
      firstDivergence = index;
      break;
    }
  }
  if (firstDivergence !== -1) {
    const segment = current[firstDivergence] ?? previous[firstDivergence]!;
    return {
      status: 'diverged',
      previousSegmentCount,
      preservedSegmentCount: countRepresentedSegments(previous.slice(0, firstDivergence)),
      firstDivergentSegment: segmentRef(segment),
    };
  }
  if (firstOpaque !== -1) {
    return {
      status: 'unknown',
      previousSegmentCount,
      preservedSegmentCount: countRepresentedSegments(previous.slice(0, firstOpaque)),
    };
  }
  return {
    status: 'preserved',
    previousSegmentCount,
    preservedSegmentCount: previousSegmentCount,
  };
}

function sameSegmentIdentity(
  left: PreparedRequestObservationSegment,
  right: PreparedRequestObservationSegment,
): boolean {
  return (
    left.kind === right.kind &&
    left.index === right.index &&
    left.role === right.role &&
    left.label === right.label
  );
}

function comparableSegments(observation: PreparedRequestObservation) {
  return observation.segments.filter((segment) => segment.cacheable);
}

function countRepresentedSegments(segments: readonly PreparedRequestObservationSegment[]): number {
  return segments.reduce((count, segment) => count + (segment.representedSegments ?? 1), 0);
}

function segmentRef(segment: PreparedRequestObservationSegment): SemanticPrefixSegmentRef {
  return {
    kind: segment.kind,
    index: segment.index,
    ...(segment.role !== undefined ? { role: segment.role } : {}),
    ...(segment.label !== undefined ? { label: segment.label } : {}),
  };
}

function unavailableContinuity(): SemanticPrefixContinuity {
  return { status: 'unavailable', previousSegmentCount: 0, preservedSegmentCount: 0 };
}

function sameRequestDomain(current: ModelCallAttempt, previous: ModelCallAttempt): boolean {
  if (
    current.sessionId !== previous.sessionId ||
    current.connectionSlug !== previous.connectionSlug ||
    current.providerId !== previous.providerId ||
    current.modelId !== previous.modelId ||
    current.requestPrefixDomain === undefined ||
    previous.requestPrefixDomain === undefined ||
    current.requestPrefixDomain !== previous.requestPrefixDomain
  ) {
    return false;
  }
  const currentPartition = exactProviderPartition(current.requestObservation!);
  const previousPartition = exactProviderPartition(previous.requestObservation!);
  return (
    currentPartition !== undefined &&
    previousPartition !== undefined &&
    currentPartition === previousPartition
  );
}

/** `undefined` means the transport/cache partition is opaque. */
function exactProviderPartition(observation: PreparedRequestObservation): string | undefined {
  const segments = observation.segments.filter((segment) => segment.kind === 'provider_options');
  if (segments.some((segment) => segment.comparison === 'opaque')) return undefined;
  return segments.map((segment) => `${segment.index}:${segment.digest}`).join('|');
}

async function readCanonicalMainAttempts(
  store: RequestPrefixLineageStore,
  sessionId: string,
  runId: string,
): Promise<ModelCallAttempt[]> {
  const attempts: ModelCallAttempt[] = [];
  for (const event of await store.readEvents(sessionId, runId)) {
    if (event.type !== 'model_call_attempt_recorded') continue;
    try {
      const attempt = decodeModelCallAttempt(event.data);
      if (
        attempt.callKind === 'main' &&
        attempt.sessionId === sessionId &&
        attempt.runId === runId &&
        attempt.attemptId === event.id
      ) {
        attempts.push(attempt);
      }
    } catch {
      // One unreadable record cannot become a guessed predecessor.
    }
  }
  return attempts;
}

function uniqueAttempt(candidates: readonly ModelCallAttempt[]): AttemptSemanticPrefixPredecessor {
  if (candidates.length !== 1) return { kind: 'unavailable' };
  return { kind: 'attempt', attempt: candidates[0]! };
}

function latestPhysicalAttempt(
  candidates: readonly ModelCallAttempt[],
): AttemptSemanticPrefixPredecessor {
  if (candidates.length === 0) return { kind: 'unavailable' };
  const highestStep = Math.max(...candidates.map((candidate) => candidate.step));
  const onStep = candidates.filter((candidate) => candidate.step === highestStep);
  const highestAttempt = Math.max(...onStep.map((candidate) => candidate.attempt));
  return uniqueAttempt(onStep.filter((candidate) => candidate.attempt === highestAttempt));
}

function uniqueDurableRunTip<T extends { readonly runId: string; readonly parentRunId?: string }>(
  runs: readonly T[],
): T | undefined {
  const byId = new Map(runs.map((run) => [run.runId, run]));
  if (byId.size !== runs.length) return undefined;

  const childByParent = new Map<string, string>();
  for (const run of runs) {
    if (!run.parentRunId || !byId.has(run.parentRunId)) continue;
    if (childByParent.has(run.parentRunId)) return undefined;
    childByParent.set(run.parentRunId, run.runId);
  }
  const tips = runs.filter((run) => !childByParent.has(run.runId));
  if (tips.length !== 1) return undefined;

  const visited = new Set<string>();
  let cursor: T | undefined = tips[0];
  while (cursor) {
    if (visited.has(cursor.runId)) return undefined;
    visited.add(cursor.runId);
    cursor = cursor.parentRunId ? byId.get(cursor.parentRunId) : undefined;
  }
  return visited.size === runs.length ? tips[0] : undefined;
}
