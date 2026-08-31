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

import type { RuntimePolicy } from '@maka/core/runtime-policy';
import type { ProxiedFetchProxy } from '@maka/runtime/network/scoped-fetch-transport';

export type RuntimePolicyProxyDomainBasis =
  | { readonly kind: 'direct' }
  | {
      readonly kind: 'proxy';
      readonly type: RuntimePolicy['networkProxy']['protocol'];
      readonly host: string;
      readonly port: number;
      readonly authentication:
        | { readonly kind: 'none' }
        | { readonly kind: 'credentials'; readonly username: string };
      readonly bypassList: readonly string[];
    };

/** The secret-free transport semantics shared by dispatch and diagnostics. */
export function runtimePolicyProxyDomainBasis(
  proxy: RuntimePolicy['networkProxy'],
): RuntimePolicyProxyDomainBasis {
  if (!proxy.enabled) return { kind: 'direct' };
  return {
    kind: 'proxy',
    type: proxy.protocol,
    host: proxy.host.trim().toLowerCase(),
    port: proxy.port,
    authentication: proxy.authEnabled
      ? { kind: 'credentials', username: proxy.username }
      : { kind: 'none' },
    bypassList: [
      ...new Set(
        [...proxy.bypassList, ...proxy.autoBypassDomains]
          .map((pattern) => pattern.trim().toLowerCase())
          .filter((pattern) => pattern.length > 0),
      ),
    ].sort(),
  };
}

export function toRuntimePolicyProxy(
  proxy: RuntimePolicy['networkProxy'],
  password: string | undefined,
): ProxiedFetchProxy | null {
  const basis = runtimePolicyProxyDomainBasis(proxy);
  if (basis.kind === 'direct') return null;
  if (basis.authentication.kind === 'credentials' && password === undefined) {
    throw new Error('Network proxy execution admission omitted its credential');
  }
  return {
    enabled: true,
    type: basis.type,
    host: basis.host,
    port: basis.port,
    ...(basis.authentication.kind === 'credentials'
      ? { username: basis.authentication.username, password }
      : {}),
    bypassList: [...basis.bypassList],
  };
}
