# Changelog

## Unreleased

### 🚀 Enhancements

- Native OpenTelemetry tracing and metrics replace MLflow hook wrappers.
  OpenTelemetry is optional via the `otel` extra; application owns the OTEL
  SDK and providers. Adds the `OtelConfig` policy via `otel=OtelConfig(...)`
  (content capture enabled by default; override fields to narrow it). MLflow
  is no longer detected or imported.
- Optional `from dspy_rlm_hooks import mlflow` helper and `mlflow` extra
  provide shared-provider, experiment destination, and DSPy autolog setup
  (autolog flags default to `True`).
- Optional `from dspy_rlm_hooks import otel` helper configures an OTLP/HTTP
  exporter and provider in one call for any OpenTelemetry backend.
- Speculative execution spans inherit the active turn's OpenTelemetry context:
  shadow dispatches run under the context captured when the turn feeds, so
  `speculation.execute` parents to the active iteration/ambient span instead
  of starting a detached trace root; claim spans still link to execution spans.

- Speculation claims wait for an already-running speculation instead of
  dispatching a duplicate race hedge when the initial wait budget expires.
  The running speculation is evicted and the real tool runs only if the
  claim ceiling is reached without resolution.
- Speculation spans and metrics now use agent-agnostic `speculation.*`
  names (`speculation.execute`, `speculation.claim`).

- `Speculator.dispatch(name, args, kwargs, source=...)` exposes direct
  speculative dispatch for hosts (such as ReAct tool-call streaming) that know
  a concrete tool call without a shadow interpreter.

### 💥 Breaking changes

- `enable_rlm_hooks_with_tracing` is a deprecated forwarding alias and no
  longer raises when MLflow is absent. Configure a shared OTEL provider instead.
- The `tracing` extra now installs `opentelemetry-sdk`, not MLflow.

## v0.1.18 (2026-11-22)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.17...v0.1.18)

### 💅 Refactors

- **pyproject.toml**: limit pytest xdist workers to half CPUs to reduce fan usage ([3b8f67d](https://github.com/thememium/dspy-rlm-hooks/commit/3b8f67d0b020f93f9b98a2729edf6d04feb3cd7f))

### 🏡 Chore

- **deps**: bump usechange to 0.1.53 ([7ce5941](https://github.com/thememium/dspy-rlm-hooks/commit/7ce5941acef6f50ac1b9af86f83981ec28aad585))
- **pytest**: add pytest-xdist for parallel test execution ([d79aabb](https://github.com/thememium/dspy-rlm-hooks/commit/d79aabb5e68e3212abb40eaccec1997cbbf47ab7))
- **deps**: bump usechange to 0.1.49 ([1e9b49e](https://github.com/thememium/dspy-rlm-hooks/commit/1e9b49e5f320072f2c820180609b09364b0a9a0a))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.17 (2026-11-11)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.16...v0.1.17)

### 🚀 Enhancements

- compatibility dspy 3 5 (#12) (#12) ([55d3c60](https://github.com/thememium/dspy-rlm-hooks/commit/55d3c60a454c236d6390b8f3a6ef6b1f53ffb6e1))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.16 (2026-10-28)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.15...v0.1.16)

### 🩹 Fixes

- speculative tool calling (#11) (#11) ([e0369df](https://github.com/thememium/dspy-rlm-hooks/commit/e0369df5ce5df2dc06d1250676683cf1ff809406))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.15 (2026-10-09)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.14...v0.1.15)

### 🚀 Enhancements

- **predict_rlm_compat**: add interpreter_factory support ([473921b](https://github.com/thememium/dspy-rlm-hooks/commit/473921bba710f34dc2cb659a93adf48a12a01058))

### 💅 Refactors

- **dspy_rlm_hooks/benchmark/fakes**: add **kwargs to _scripted_generate_action ([04299ec](https://github.com/thememium/dspy-rlm-hooks/commit/04299ec6dcb3d9dd39e29a4f5dbec8ed5af0597e))
- adapt timed_iteration signature for DSPy ≥3.4 compatibility ([2d0b3df](https://github.com/thememium/dspy-rlm-hooks/commit/2d0b3df1155b51f0e30c5f5ba431e2fa52a0f06d))
- **dspy_rlm_hooks**: support interpreter_factory for DSPy 3.4 ([ca8c737](https://github.com/thememium/dspy-rlm-hooks/commit/ca8c7376f6b9bba6e414d66178ebf502d8ea7cd0))
- **patcher**: add interpreter_factory support for DSPy ≥ 3.4 ([53f51fd](https://github.com/thememium/dspy-rlm-hooks/commit/53f51fd8f8370fc7be61c15adb497eb7ea25569b))

### ✅ Tests

- **speculation**: add coverage tests for interpreter_factory argument forwarding ([44ee48c](https://github.com/thememium/dspy-rlm-hooks/commit/44ee48cac96a458f1f696fe67081c562beba6b8a))
- **core**: add coverage tests for DSPy >=3.4 interpreter_factory ([3426c33](https://github.com/thememium/dspy-rlm-hooks/commit/3426c335dbb254c1af9261ceac8b178b4361b769))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.14 (2026-09-07)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.13...v0.1.14)

### 💅 Refactors

- **smoke_test**: use __all__ for public API validation ([ffc21ca](https://github.com/thememium/dspy-rlm-hooks/commit/ffc21cac7c0947706cd789fbec4d8b3eb51afd15))

### 🏡 Chore

- **ci**: update CI to use Python 3.12 and add smoke test script ([aaa54e6](https://github.com/thememium/dspy-rlm-hooks/commit/aaa54e6b1b92d7dc64937676e2ddccee480aeb1f))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.13 (2026-09-07)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.12...v0.1.13)

### 🚀 Enhancements

- **dspy_rlm_hooks**: expose Spec and SpecTool as public API ([c3b7add](https://github.com/thememium/dspy-rlm-hooks/commit/c3b7add770ca2899fafd1730aa35ba83301db6ce))
- **speculation**: add SpeculativeToolRequest and wrapper for user tools ([7ab24ac](https://github.com/thememium/dspy-rlm-hooks/commit/7ab24ac18cd81392d313361835d5a1e9f27778ed))

### 💅 Refactors

- **speculation**: clean up duplicate imports and simplify import statements ([2c257cf](https://github.com/thememium/dspy-rlm-hooks/commit/2c257cf140e3e16f5d7432d7c06da12447cc4432))

### 📖 Documentation

- **readme**: replace speculative() usage with SpecTool in usage section ([f0f6caf](https://github.com/thememium/dspy-rlm-hooks/commit/f0f6cafc75d593170f1bbfaf1b71723b9bc1fffd))
- **README**: update speculation API examples and clarify SpecTool usage ([8391e7f](https://github.com/thememium/dspy-rlm-hooks/commit/8391e7f3a7ef632edad62bb2783ee2d8fce2f5d6))

### 🏡 Chore

- Refactor and enhance speculation and benchmark modules with tests (#10) (#10) ([c8427ea](https://github.com/thememium/dspy-rlm-hooks/commit/c8427eabbeee422254054024bc1f84f8a936f550))

### ✅ Tests

- **speculation**: add tuple pair and nameless tool tests ([34d96d3](https://github.com/thememium/dspy-rlm-hooks/commit/34d96d3227d656734e72e979ceb21c7c5ca4df3c))
- **speculation**: add alias tests for Spec and SpecTool ([a1897e9](https://github.com/thememium/dspy-rlm-hooks/commit/a1897e924a88a8c4eb051e17010b46bb2a176866))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.12 (2026-09-06)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.11...v0.1.12)

### 🔥 Performance

- Enhance speculation performance with benchmarks and optimizations (#9) (#9, #7, #8) ([c7df440](https://github.com/thememium/dspy-rlm-hooks/commit/c7df44007173685bd94b20de6ee20eb735220e00))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.11 (2026-09-03)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.10...v0.1.11)

### 🩹 Fixes

- speculative tool calling hash miss (#6) (#6) ([6efebc2](https://github.com/thememium/dspy-rlm-hooks/commit/6efebc2196cd747230a5b12228764ea8e0e93fa3))

### 💅 Refactors

- **streaming.py**: remove guard clauses and final line checks ([92ac571](https://github.com/thememium/dspy-rlm-hooks/commit/92ac57158a0328b4c71b3aeade79b3db165a539f))

### ✅ Tests

- **streaming**: cover remaining reachable branches in streaming.py ([d7cfc6a](https://github.com/thememium/dspy-rlm-hooks/commit/d7cfc6afed5995f76312501acd95ed99dc8a342f))
- add coverage tests for tracing edge/fallback branches ([d113c37](https://github.com/thememium/dspy-rlm-hooks/commit/d113c376d7fb2bd7e008aa4ad4b4831ea362fac8))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.10 (2026-08-26)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.9...v0.1.10)

### 🩹 Fixes

- **streaming**: iterative repair_tail avoids RecursionError on long tails ([7857eee](https://github.com/thememium/dspy-rlm-hooks/commit/7857eeed5f2c9d1088b20c8562b6d3979859995d))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.9 (2026-08-26)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.8...v0.1.9)

### 🚀 Enhancements

- Adds mlflow tracing, Speculative programatic tool calling, and Fixes for backward compatibility  (#5) (#5) ([a4361dd](https://github.com/thememium/dspy-rlm-hooks/commit/a4361dd235bd05c573c5029f39a6c7119ea17898))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.8 (2026-07-12)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.7...v0.1.8)

### 🚀 Enhancements

- **example**: add async context injection example ([a717488](https://github.com/thememium/dspy-rlm-hooks/commit/a7174886ef3a9d4f6d9061422199a323e5835888))
- add feature request issue template ([875760b](https://github.com/thememium/dspy-rlm-hooks/commit/875760b8857de51c81d664015e4c6f2356842bce))
- **dspy_rlm_hooks**: add py.typed to enable static type checking ([8d12e90](https://github.com/thememium/dspy-rlm-hooks/commit/8d12e9027c58f33ad7f88d1c0f7ea49f70d5eef2))
- **pyproject.toml**: add pytest‑cov and test‑cov script ([7cf0840](https://github.com/thememium/dspy-rlm-hooks/commit/7cf0840b74847c47f6f34a93976eff87cc79bdf2))

### 📖 Documentation

- add error_retry example demonstrating post_execution_hook usage ([8c2572c](https://github.com/thememium/dspy-rlm-hooks/commit/8c2572cf3716518974ec3613a4eaace8decf4fa5))
- add code_sanitizer example to demonstrate pre_execution_hook safety ([449ac22](https://github.com/thememium/dspy-rlm-hooks/commit/449ac2275cff28e2e83087a9916680367e783078))
- add budget guard example for cost control ([92c1ddb](https://github.com/thememium/dspy-rlm-hooks/commit/92c1ddb5d36fa838a7108e2a5890529d5a775fb6))
- **README**: add full contributing guide link for detailed setup instructions ([b7bdbcd](https://github.com/thememium/dspy-rlm-hooks/commit/b7bdbcddba5f8a38e3c97f8313fcc4e304898536))
- **contributing**: update project structure section with new files and examples ([f4fb3c9](https://github.com/thememium/dspy-rlm-hooks/commit/f4fb3c96754a86ec6ab5478c21aa2a901ddba3d4))
- add pull‑request template ([4f419dc](https://github.com/thememium/dspy-rlm-hooks/commit/4f419dc0376c4813e18830f044a401a42c356a30))

### 🏡 Chore

- **pyproject.toml**: bump usechange to 0.1.44 ([f3d43f1](https://github.com/thememium/dspy-rlm-hooks/commit/f3d43f1fdf4815a859778320e4989ad318f7521b))
- **auto**: delete obsolete coverage artifacts and scripts ([537e495](https://github.com/thememium/dspy-rlm-hooks/commit/537e4958d6a590f8aaf0ee990a0e7a9536de4f4e))
- add .auto to .gitignore ([79145ea](https://github.com/thememium/dspy-rlm-hooks/commit/79145eacc3151745f12d5d5e3b07a49b4ccccb20))

### ✅ Tests

- improve test coverage (#4) (#4) ([caeb48f](https://github.com/thememium/dspy-rlm-hooks/commit/caeb48fc8d3853ad668bbea857efd05af22858e8))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.7 (2026-06-13)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.6...v0.1.7)

### 🚀 Enhancements

- **dspy_rlm_hooks**: expose _is_predict_rlm when predict-rlm installed ([9e7efb6](https://github.com/thememium/dspy-rlm-hooks/commit/9e7efb6672131cadc11b94eb5819802dedd228e1))
- add PredictRLM compatibility layer for dspy-rlm-hooks ([82a5d42](https://github.com/thememium/dspy-rlm-hooks/commit/82a5d42ff5ca27f6beb56e258118dd161ad95351))
- **patcher**: add PredictRLM hook compatibility ([bf0d7e9](https://github.com/thememium/dspy-rlm-hooks/commit/bf0d7e910b69bec1b0fc47dc723ecb43b7a02631))

### 📖 Documentation

- simplify hook reference tables ([a9816f4](https://github.com/thememium/dspy-rlm-hooks/commit/a9816f4e2bab1406c35cc0c72589a1e9c91e8e01))
- **README.md**: add PredictRLM support details and updated hook tables ([e7a73b5](https://github.com/thememium/dspy-rlm-hooks/commit/e7a73b563ce097372d219201e7a3d9ada468a18e))

### 🏡 Chore

- **deps**: bump usechange to 0.1.43 ([c68e2cb](https://github.com/thememium/dspy-rlm-hooks/commit/c68e2cbc9ee1cd5f03e71b66e70c5bb9b200f10d))
- **pyproject**: add optional dependency predict‑rlm ([aeaa057](https://github.com/thememium/dspy-rlm-hooks/commit/aeaa0575bc53d13531d229bc6d9b844b688c742f))
- add .omo and .plansas to .gitignore ([06660b9](https://github.com/thememium/dspy-rlm-hooks/commit/06660b9fefd0660eab7d0bc99e526da135c71c07))

### ✅ Tests

- add extensive tests for dspy_rlm_hooks.predict_rlm_compat ([b3c93db](https://github.com/thememium/dspy-rlm-hooks/commit/b3c93db3de7e3e5df53b322c4e4014abe085324d))

### Other Changes

- Merge pull request #3 from thememium/feat/adds-predict-rlm-support (#3) ([2ce77d7](https://github.com/thememium/dspy-rlm-hooks/commit/2ce77d75d36425f47580a0e2fcd68267cd986cef))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.6 (2026-06-06)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.5...v0.1.6)

### 🏡 Chore

- bump usechange to 0.1.35 ([6217ddd](https://github.com/thememium/dspy-rlm-hooks/commit/6217dddbce0dc5b0f612dc1c91cec02c92abeea3))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.5 (2026-06-06)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.4...v0.1.5)

### 🏡 Chore

- bump usechange to 0.1.35 ([6217ddd](https://github.com/thememium/dspy-rlm-hooks/commit/6217dddbce0dc5b0f612dc1c91cec02c92abeea3))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.4 (2026-05-18)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.3...v0.1.4)

### 📖 Documentation

- **rlm**: replace Mermaid flowchart with ASCII diagram ([b15a553](https://github.com/thememium/dspy-rlm-hooks/commit/b15a5539114a29ddaec58ec9623800df6d1bdc2c))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.3 (2026-05-18)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.2...v0.1.3)

### 🚀 Enhancements

- **workflow**: add publish.yml for CI/CD publishing ([459917f](https://github.com/thememium/dspy-rlm-hooks/commit/459917ff2c93921e57408d0a2ef3c64e40603ff2))

### 🏡 Chore

- **pyproject.toml**: remove MIT license classifier ([916a581](https://github.com/thememium/dspy-rlm-hooks/commit/916a581c3fd786de0c039f355795fcab21e3b751))
- **pyproject**: add descriptive metadata, license, classifiers and package discovery ([51800f0](https://github.com/thememium/dspy-rlm-hooks/commit/51800f02817e798b60916ef4ce63674c6440bba1))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.2 (2026-05-18)

[Compare changes](https://github.com/thememium/dspy-rlm-hooks/compare/v0.1.1...v0.1.2)

### 🩹 Fixes

- **utils**: handle language‑tagged and adjacent code fences ([27c526c](https://github.com/thememium/dspy-rlm-hooks/commit/27c526c438a6a649200f7f4467292b99ff0ef1ff))

### 💅 Refactors

- **conftest**: add dotenv loading ([a90979c](https://github.com/thememium/dspy-rlm-hooks/commit/a90979ce004945eb822f5c992e446d7264445fd4))
- **pyproject.toml**: collapse markers array to single line ([773bdcc](https://github.com/thememium/dspy-rlm-hooks/commit/773bdcc08aeada072ef54fe4c6d01818d15ca460))
- **test**: improve formatting and consistency of test suite ([b098bca](https://github.com/thememium/dspy-rlm-hooks/commit/b098bca96e584292b846f6bf16de76089039d4a4))
- **dspy_rlm_hooks/__init__.py**: add __version__ and reformat imports ([4ac0274](https://github.com/thememium/dspy-rlm-hooks/commit/4ac02746c44f7f3fe466862f806d1e9ced51483a))
- **dspy_rlm_hooks**: add async runner helper and streamline imports ([a45950c](https://github.com/thememium/dspy-rlm-hooks/commit/a45950cc522c1b4517ca7bbd3e250684ee06b05d))

### 📖 Documentation

- add bug report issue template ([68d94f2](https://github.com/thememium/dspy-rlm-hooks/commit/68d94f206086517f66fc31f2cbd5c6dbcbc36acd))
- add contributing guide ([dd7dd7d](https://github.com/thememium/dspy-rlm-hooks/commit/dd7dd7dc0e9a56d7e41fb5d388c7f95734aff32f))
- add SECURITY.md with reporting process and security practices ([05d1594](https://github.com/thememium/dspy-rlm-hooks/commit/05d159407a085d8cd0ab41cca69a3e3c86039bb5))

### 🏡 Chore

- **pyproject**: add filterwarnings to suppress deprecation warnings ([9c1dcf5](https://github.com/thememium/dspy-rlm-hooks/commit/9c1dcf5c400959a42c12cbe4f70be4262a5e01ab))
- **pyproject**: add python-dotenv and e2e test script ([c24e842](https://github.com/thememium/dspy-rlm-hooks/commit/c24e8423070ba969c95da71f6d21316e976e4ee3))
- **pytest**: add pytest‑asyncio and async test configuration ([fdcd5f0](https://github.com/thememium/dspy-rlm-hooks/commit/fdcd5f068c88aa527dfc167361f927ef2d7967dd))
- add MIT license file ([312158a](https://github.com/thememium/dspy-rlm-hooks/commit/312158a2b8337dee6fcfd60e9b8d5740cf295b53))

### ✅ Tests

- improve LLM call exception handling in end‑to‑end tests ([2a5dba9](https://github.com/thememium/dspy-rlm-hooks/commit/2a5dba9d5161495b70aadf9c9a9e9169398e1267))
- add DSPy 3.1+ compatibility tests ([e923ab4](https://github.com/thememium/dspy-rlm-hooks/commit/e923ab42211821a60cabb53be46552c329ed6135))
- add tests for _strip_code_fences utility ([b0deccb](https://github.com/thememium/dspy-rlm-hooks/commit/b0deccb1417aaaced6f06d66001fd73eeeecc545))
- **smoke**: add smoke tests for package import and API presence ([ad20b23](https://github.com/thememium/dspy-rlm-hooks/commit/ad20b23dc1db17a63bda31d37639e7ac3db397cd))
- add comprehensive patcher tests ([b41b33b](https://github.com/thememium/dspy-rlm-hooks/commit/b41b33be4ccc2930b45eb8c71b08c71ff7d3da36))
- **hooks**: add comprehensive lifecycle hook tests ([98fb0cd](https://github.com/thememium/dspy-rlm-hooks/commit/98fb0cdd614c489702fd7886f8c2dcd7daeb4587))
- **e2e**: add comprehensive end‑to‑end tests for RLM hooks ([8d37b73](https://github.com/thememium/dspy-rlm-hooks/commit/8d37b73e1458308541c413ec13f46a85badd4d72))
- add comprehensive tests for enable/disable rlm hooks ([f37b9d9](https://github.com/thememium/dspy-rlm-hooks/commit/f37b9d95f0f72877246bcdcc5bb7c41b97ee9684))
- **test_async**: add async hook tests ([c34e82d](https://github.com/thememium/dspy-rlm-hooks/commit/c34e82d524f5a15b3a925c80879e0dfaf8646350))
- add shared pytest fixtures for dspy-rlm-hooks ([3a48770](https://github.com/thememium/dspy-rlm-hooks/commit/3a48770b0862f185b3b013aa105ba39aaa74a424))

### 🎨 Styles

- **dspy_rlm_hooks**: reformat import statements for consistency ([5b75f48](https://github.com/thememium/dspy-rlm-hooks/commit/5b75f483e96aa7b6fcfa38ab4735aba883e30574))

### Other Changes

- Merge pull request #1 from thememium/feat/add-tests (#1) ([9e5a248](https://github.com/thememium/dspy-rlm-hooks/commit/9e5a248db880885f4b8a96d98a18694440ac4608))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.1 (2026-05-17)

### 🚀 Enhancements

- **dspy_rlm_hooks**: add lifecycle hooks and public API for RLM ([58bb10d](https://github.com/thememium/dspy-rlm-hooks/commit/58bb10df0beab6429aed8d294c34a4828d61f168))
- **dspys**: add lifecycle hooks for DSPy RLM via monkey‑patch ([bdd12f2](https://github.com/thememium/dspy-rlm-hooks/commit/bdd12f250c4cc5afa75355007485ce896df46d08))
- **dspy_rlm_hooks**: add type definitions for hook system ([863489a](https://github.com/thememium/dspy-rlm-hooks/commit/863489a49517c4dfb0bbb88f96b8e286130815a7))
- **dspy_rlm_hooks**: add _strip_code_fences utility ([38e62e3](https://github.com/thememium/dspy-rlm-hooks/commit/38e62e3786ed2dfbedd14e558e158cbab74491b6))

### 📖 Documentation

- add comprehensive README with usage and development guide ([6c81749](https://github.com/thememium/dspy-rlm-hooks/commit/6c81749c98348523eee94d56d5715515ac9eb799))

### 🏡 Chore

- **deps**: downgrade dspy to 3.1.0 and pydantic to 2.0.0 ([709ceea](https://github.com/thememium/dspy-rlm-hooks/commit/709ceeafdf9658d77ec2b9480f8e837b6eb0dbff))
- **pyproject**: add dspy and pydantic dependencies, remove scripts, bump ty ([39154da](https://github.com/thememium/dspy-rlm-hooks/commit/39154dacc760de02930fef20e4059dc8aa1006a9))

### Contributors

- Edward Boswell <thememium@gmail.com>
