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

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type {
  ModelCallAttempt,
  PreparedRequestObservation,
  PreparedRequestObservationSegment,
} from '@maka/core/model-call-attempt';
import {
  deriveAttemptSemanticPrefixContinuity,
  deriveSemanticPrefixContinuity,
  resolveRequestPrefixPredecessor,
} from '../semantic-prefix-continuity.js';

test('reports preserved when the next request only appends model-facing segments', () => {
  const previous = observation([
    segment('system_prompt', 0, 'system'),
    segment('message', 0, 'user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);
  const current = observation([...previous.segments, segment('message', 2, 'user-2', 'user')]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current,
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'preserved',
      previousSegmentCount: 3,
      preservedSegmentCount: 3,
    },
  );
});

test('reports the first model-facing segment whose prior content changed', () => {
  const previous = observation([
    segment('system_prompt', 0, 'system'),
    segment('message', 0, 'user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);
  const current = observation([
    segment('system_prompt', 0, 'system'),
    segment('message', 0, 'changed-user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current,
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'diverged',
      previousSegmentCount: 3,
      preservedSegmentCount: 1,
      firstDivergentSegment: { kind: 'message', index: 0, role: 'user' },
    },
  );
});

test('reports the deleted prior segment as the first divergence', () => {
  const previous = observation([
    segment('message', 0, 'user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([segment('message', 0, 'user-1', 'user')]),
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'diverged',
      previousSegmentCount: 2,
      preservedSegmentCount: 1,
      firstDivergentSegment: { kind: 'message', index: 1, role: 'assistant' },
    },
  );
});

test('reports an inserted segment at the insertion boundary', () => {
  const previous = observation([
    segment('message', 0, 'user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([
        segment('message', 0, 'user-1', 'user'),
        segment('message', 1, 'inserted', 'user'),
        segment('message', 2, 'assistant-1', 'assistant'),
      ]),
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'diverged',
      previousSegmentCount: 2,
      preservedSegmentCount: 1,
      firstDivergentSegment: { kind: 'message', index: 1, role: 'user' },
    },
  );
});

test('reports the first reordered segment as the divergence', () => {
  const previous = observation([
    segment('message', 0, 'user-1', 'user'),
    segment('message', 1, 'assistant-1', 'assistant'),
  ]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([
        segment('message', 0, 'assistant-1', 'assistant'),
        segment('message', 1, 'user-1', 'user'),
      ]),
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'diverged',
      previousSegmentCount: 2,
      preservedSegmentCount: 0,
      firstDivergentSegment: { kind: 'message', index: 0, role: 'assistant' },
    },
  );
});

test('reports unknown instead of preserved across an opaque segment', () => {
  const previous = observation([
    segment('system_prompt', 0, 'system'),
    opaqueSegment('message', 0, 'redacted-summary', 4, 'assistant'),
  ]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: previous,
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'unknown',
      previousSegmentCount: 5,
      preservedSegmentCount: 1,
    },
  );
});

test('reports a known segment-structure change before opaque content', () => {
  const previous = observation([opaqueSegment('message', 0, 'redacted-before', 1, 'assistant')]);
  const current = observation([opaqueSegment('system_prompt', 0, 'redacted-after', 1)]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current,
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'diverged',
      previousSegmentCount: 1,
      preservedSegmentCount: 0,
      firstDivergentSegment: { kind: 'system_prompt', index: 0 },
    },
  );
});

test('does not let an appended opaque tail hide a fully preserved prefix', () => {
  const previous = observation([segment('message', 0, 'user-1', 'user')]);

  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([
        ...previous.segments,
        opaqueSegment('message', 1, 'bounded-tail', 3, 'assistant'),
      ]),
      predecessor: { kind: 'observation', observation: previous },
    }),
    {
      status: 'preserved',
      previousSegmentCount: 1,
      preservedSegmentCount: 1,
    },
  );
});

test('reports no predecessor for the first request in a causal lane', () => {
  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([segment('message', 0, 'user-1', 'user')]),
      predecessor: { kind: 'none' },
    }),
    {
      status: 'no_predecessor',
      previousSegmentCount: 0,
      preservedSegmentCount: 0,
    },
  );
});

test('reports unavailable when a dispatched predecessor has no observation', () => {
  assert.deepEqual(
    deriveSemanticPrefixContinuity({
      current: observation([segment('message', 0, 'user-2', 'user')]),
      predecessor: { kind: 'unavailable' },
    }),
    {
      status: 'unavailable',
      previousSegmentCount: 0,
      preservedSegmentCount: 0,
    },
  );
});

test('does not compare equal content across a different provider domain', () => {
  const request = observation([segment('message', 0, 'user-1', 'user')]);

  assert.deepEqual(
    deriveAttemptSemanticPrefixContinuity(
      modelAttempt({ attemptId: 'current', requestObservation: request }),
      {
        kind: 'attempt',
        attempt: modelAttempt({
          attemptId: 'previous',
          providerId: 'openai',
          requestObservation: request,
        }),
      },
    ),
    { status: 'unavailable', previousSegmentCount: 0, preservedSegmentCount: 0 },
  );
});

test('does not compare equal content across different effective request domains', () => {
  const request = observation([segment('message', 0, 'user-1', 'user')]);

  assert.deepEqual(
    deriveAttemptSemanticPrefixContinuity(
      modelAttempt({
        attemptId: 'current',
        requestPrefixDomain: digest('connection-account-b'),
        requestObservation: request,
      }),
      {
        kind: 'attempt',
        attempt: modelAttempt({
          attemptId: 'previous',
          requestPrefixDomain: digest('connection-account-a'),
          requestObservation: request,
        }),
      },
    ),
    { status: 'unavailable', previousSegmentCount: 0, preservedSegmentCount: 0 },
  );
});

test('does not compare a current domain-aware request to a historical unqualified attempt', () => {
  const request = observation([segment('message', 0, 'user-1', 'user')]);

  assert.deepEqual(
    deriveAttemptSemanticPrefixContinuity(
      modelAttempt({
        attemptId: 'current',
        requestPrefixDomain: digest('connection-account-a'),
        requestObservation: request,
      }),
      {
        kind: 'attempt',
        attempt: modelAttempt({
          attemptId: 'previous',
          requestObservation: request,
        }),
      },
    ),
    { status: 'unavailable', previousSegmentCount: 0, preservedSegmentCount: 0 },
  );
});

test('selects the predecessor from the durable previous-root-turn authority', async () => {
  const previous = modelAttempt({
    attemptId: 'previous',
    runId: 'run-1',
    turnId: 'turn-1',
    requestObservation: observation([segment('message', 0, 'user-1', 'user')]),
  });
  const current = modelAttempt({
    attemptId: 'current',
    runId: 'run-2',
    turnId: 'turn-2',
    requestObservation: observation([segment('message', 0, 'user-1', 'user')]),
  });

  const resolved = await resolveRequestPrefixPredecessor({
    current,
    lineage: {},
    store: {
      readRootTurnAdmission: async (_sessionId, turnId) =>
        turnId === 'turn-2' ? { runId: 'run-2', previousRootTurnId: 'turn-1' } : undefined,
      listSessionRuns: async () => [{ runId: 'run-1', turnId: 'turn-1' }],
      readEvents: async () => [attemptEvent(previous)],
    },
  });

  assert.equal(resolved.kind, 'attempt');
  if (resolved.kind === 'attempt') assert.equal(resolved.attempt.attemptId, 'previous');
});

test('selects the unique durable continuation tip of the previous root turn', async () => {
  const source = modelAttempt({
    attemptId: 'source-attempt',
    runId: 'source-run',
    turnId: 'turn-1',
  });
  const continuation = modelAttempt({
    attemptId: 'continuation-attempt',
    runId: 'continuation-run',
    turnId: 'turn-1',
  });
  const current = modelAttempt({
    attemptId: 'current',
    runId: 'current-run',
    turnId: 'turn-2',
  });

  const resolved = await resolveRequestPrefixPredecessor({
    current,
    lineage: {},
    store: {
      readRootTurnAdmission: async () => ({
        runId: 'current-run',
        previousRootTurnId: 'turn-1',
      }),
      listSessionRuns: async () => [
        { runId: 'source-run', turnId: 'turn-1' },
        {
          runId: 'continuation-run',
          turnId: 'turn-1',
          parentRunId: 'source-run',
          continuationSource: { kind: 'safe_boundary' },
        },
      ],
      readEvents: async (_sessionId, runId) =>
        runId === 'source-run' ? [attemptEvent(source)] : [attemptEvent(continuation)],
    },
  });

  assert.equal(resolved.kind, 'attempt');
  if (resolved.kind === 'attempt') {
    assert.equal(resolved.attempt.attemptId, 'continuation-attempt');
  }
});

test('a retry selects only the previous physical attempt of its logical call', async () => {
  const previous = modelAttempt({ attemptId: 'attempt-0', attempt: 0 });
  const unrelated = modelAttempt({
    logicalCallId: 'other-call',
    attemptId: 'other-attempt',
    attempt: 0,
  });
  const current = modelAttempt({ attemptId: 'attempt-1', attempt: 1 });

  const resolved = await resolveRequestPrefixPredecessor({
    current,
    lineage: {},
    store: {
      listSessionRuns: async () => [],
      readEvents: async () => [attemptEvent(unrelated), attemptEvent(previous)],
    },
  });

  assert.equal(resolved.kind, 'attempt');
  if (resolved.kind === 'attempt') assert.equal(resolved.attempt.attemptId, 'attempt-0');
});

test('an overlapping turn never skips its unavailable durable predecessor', async () => {
  const older = modelAttempt({ attemptId: 'older', runId: 'run-1', turnId: 'turn-1' });
  const current = modelAttempt({ attemptId: 'current', runId: 'run-3', turnId: 'turn-3' });

  const resolved = await resolveRequestPrefixPredecessor({
    current,
    lineage: {},
    store: {
      readRootTurnAdmission: async () => ({
        runId: 'run-3',
        previousRootTurnId: 'turn-2',
      }),
      listSessionRuns: async () => [
        { runId: 'run-1', turnId: 'turn-1' },
        { runId: 'run-2', turnId: 'turn-2' },
      ],
      readEvents: async (_sessionId, runId) => (runId === 'run-1' ? [attemptEvent(older)] : []),
    },
  });

  assert.deepEqual(resolved, { kind: 'unavailable' });
});

function observation(segments: PreparedRequestObservationSegment[]): PreparedRequestObservation {
  return {
    schemaVersion: 1,
    digest: digest(`request:${segments.map((item) => item.digest).join(',')}`),
    bytes: segments.reduce((total, item) => total + item.bytes, 0),
    segments,
  };
}

function segment(
  kind: PreparedRequestObservationSegment['kind'],
  index: number,
  identity: string,
  role?: string,
): PreparedRequestObservationSegment {
  return {
    kind,
    index,
    cacheable: kind !== 'provider_options',
    comparison: 'exact',
    digest: digest(identity),
    bytes: identity.length,
    ...(role ? { role } : {}),
  };
}

function opaqueSegment(
  kind: PreparedRequestObservationSegment['kind'],
  index: number,
  identity: string,
  representedSegments: number,
  role?: string,
): PreparedRequestObservationSegment {
  return {
    ...segment(kind, index, identity, role),
    comparison: 'opaque',
    representedSegments,
  };
}

function digest(identity: string): `sha256:${string}` {
  return `sha256:${Buffer.from(identity).toString('hex').padEnd(64, '0').slice(0, 64)}`;
}

function modelAttempt(overrides: Partial<ModelCallAttempt> = {}): ModelCallAttempt {
  return {
    schemaVersion: 1,
    logicalCallId: 'call-1',
    attemptId: 'attempt-1',
    traceId: 'trace-1',
    sessionId: 'session-1',
    runId: 'run-1',
    turnId: 'turn-1',
    step: 0,
    attempt: 0,
    callKind: 'main',
    connectionSlug: 'primary',
    providerId: 'anthropic',
    modelId: 'claude',
    requestPrefixDomain: digest('default-request-domain'),
    startedAt: 1,
    completedAt: 2,
    latencyMs: 1,
    status: 'completed',
    usageBasis: 'missing',
    costBasis: 'unpriced',
    ...overrides,
  };
}

function attemptEvent(attempt: ModelCallAttempt) {
  return {
    type: 'model_call_attempt_recorded',
    id: attempt.attemptId,
    sessionId: attempt.sessionId,
    runId: attempt.runId,
    turnId: attempt.turnId,
    ts: attempt.completedAt,
    data: { ...attempt },
  };
}
