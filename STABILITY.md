# Stability

Zhivex AI SDK uses three stability levels so production integrators can understand which surfaces are intended to remain predictable over time.

The `zhivex_ai` package root remains the compatibility entrypoint for the existing public surface. New application code should use the root for the Stable agent-first core and the focused namespaces documented below for extension areas. Deep imports from implementation modules are not part of the public contract unless this document names an explicit exception.

The machine-readable stability contract lives in `src/zhivex_ai/api_stability.py`. That manifest classifies every symbol exported through `zhivex_ai.__all__` as `stable`, `beta`, or `experimental`; each symbol is declared once at its current level. The export inventories below are generated from that manifest by `scripts/generate_stability_docs.py`, and CI fails when they drift or when a hand-written bullet lists an export under the wrong level.

Related documents:

- [README.md](./README.md)
- [VERSIONING.md](./VERSIONING.md)
- [CHANGELOG.md](./CHANGELOG.md)
- [docs/PARITY_MATRIX.md](./docs/PARITY_MATRIX.md)
- [SECURITY.md](./SECURITY.md)
- [docs/OPERATIONS.md](./docs/OPERATIONS.md)
- [docs/EVALUATIONS.md](./docs/EVALUATIONS.md)
- [docs/PROTOCOLS.md](./docs/PROTOCOLS.md)
- [docs/SCOPE.md](./docs/SCOPE.md)

Internal execution/storage modules are implementation details; use the documented entrypoints after the architecture refactor. Additive budgets, retention and pool ownership options inherit the stability of their owning API and do not promote any native resource or the distribution to GA.

## Import Boundaries

The recommended public import paths are:

- `zhivex_ai` for the Stable portable foundation, agent runtime, provider factories, gateway, and backend transport contracts
- `zhivex_ai.evals` for Beta evaluation APIs
- `zhivex_ai.model_profiles` for Beta per-model capability and base model declarations
- `zhivex_ai.decisions` for the Beta cross-provider decisions contract
- `zhivex_ai.workflows` for the Stable declarative and durable workflow core plus clearly identified Beta named-engine factories
- `zhivex_ai.integrations.protocols` for Beta A2A and AG-UI
- `zhivex_ai.integrations.responses` for Beta Responses-compatible hosting
- `zhivex_ai.beta.agents` for Beta agent guardrails, approval policies, safety and subagent helpers
- `zhivex_ai.beta.audio` for Beta speech and transcription APIs
- `zhivex_ai.beta.foundation` for Beta message helpers, content parts and custom model contracts
- `zhivex_ai.beta.middleware` for Beta model middleware, caches and circuit breakers
- `zhivex_ai.beta.models` for Beta the bundled model catalog and provider capability discovery
- `zhivex_ai.beta.native` for Beta provider-native tools, data payloads and resource clients
- `zhivex_ai.beta.observability` for Beta tracing, OpenTelemetry and cost estimation
- `zhivex_ai.beta.skills` for Beta packaged skill loading, installation and execution
- `zhivex_ai.beta.ui` for Beta UI message parsing and serialization
- `zhivex_ai.live` for Stable normalized realtime sessions and live-agent orchestration
- `zhivex_ai.experimental` for Experimental provider-native live and non-portable provider surfaces

Every Beta and Experimental root export has a focused namespace. Existing top-level Beta and Experimental imports remain available for compatibility in the current Beta release line and are not deprecated. A focused namespace changes the recommended ownership boundary; it does not promote the symbols inside it. New Beta or Experimental features should land in a focused namespace and should not expand the package root by default.

## Stable

These APIs are the supported public contract for application code and production integrations.

<!-- BEGIN GENERATED STABLE EXPORTS -->
280 root exports are Stable.

### Core

- agent: `Agent`, `AgentCheckpoint`, `AgentChildRun`, `AgentContext`, `AgentHandoff`, `AgentHooks`, `AgentMiddleware`, `AgentMiddlewareNext`, `AgentObserver`, `AgentRegistry`, `AgentReplayEvent`, `AgentReplayResult`, `AgentRunRequest`, `AgentRunResult`, `AgentRunSnapshot`, `AgentRunState`, `AgentRunStatus`, `AgentRunStep`, `AgentRunStore`, `AgentRunTreeCancellationResult`, `AgentRuntime`, `AgentSession`, `AgentSkillActivatedEvent`, `AgentSkillSkippedEvent`, `AgentStreamResult`, `AgentToolApprovalEvent`, `AgentTrace`, `ApprovalDecision`, `DynamicInstructions`, `PendingApproval`, `PostgresAgentRunStore`, `ToolApprovalRequest`, `ToolRegistry`, `agent_run_state_from_json`, `agent_run_state_to_json`, `cancel_agent_run`, `cancel_agent_run_tree`, `clear_agent_session_skills`, `create_agent_run_snapshot`, `create_agent_session`, `create_mcp_tool_registry`, `create_postgres_agent_memory_store`, `create_postgres_agent_run_store`, `create_postgres_checkpoint_store`, `deserialize_agent_run_state`, `discover_mcp_tools`, `get_agent_session_skills`, `get_pending_agent_approvals`, `handoff_to`, `load_agent_session`, `mcp_http_server`, `mcp_stdio_server`, `replay_agent_run`, `resume_agent`, `resume_agent_run`, `run_agent`, `serialize_agent_run_state`, `set_agent_session_skills`, `stream_agent`
- errors: `AgentEventDeliveryError`, `AgentRunCancelled`, `ConfigurationError`, `ProviderConnectionError`, `ProviderHTTPError`, `ProviderResponseError`, `ToolExecutionOutcomeUnknown`, `UnsupportedFeatureError`, `ValidationError`, `ZhivexAIError`
- foundation: `embed`, `embed_content`, `embed_content_many`, `embed_many`, `generate_grounded_text`, `generate_object`, `generate_text`, `stream_object`, `stream_text`
- gateway: `GatewayAttempt`, `GatewayConfig`, `GatewayError`, `GatewayImageAttachment`, `GatewayMessage`, `GatewayModelTarget`, `GatewayObjectResponse`, `GatewayResponse`, `create_gateway`
- messages: `tool`
- provider: `create_anthropic`, `create_azure_openai`, `create_deepseek`, `create_gemini`, `create_kimi`, `create_meta`, `create_openai`, `create_qwen`, `create_vertex`, `create_vllm`
- skills: `SkillDefinition`, `SkillDependency`, `SkillRegistry`, `discover_skills`, `load_skill`, `skill`
- transport: `HTTPResponse`, `HTTPTransport`, `aclose_default_clients`, `stream_sse`, `to_sse_response`, `to_sse_stream`, `to_text_stream`, `to_text_stream_response`, `to_ui_message_stream_response`
- types: `EmbedOutput`, `EmbeddingContent`, `EmbeddingModel`, `FinishReason`, `GenerateGroundedTextOutput`, `GenerateObjectOutput`, `GenerateTextOutput`, `GroundedLanguageModel`, `LanguageModel`, `ModelMessage`, `StreamEvent`, `StreamObjectResult`, `StreamTextResult`, `TokenUsage`, `ToolCall`, `ToolDefinition`, `ToolExecutionContext`, `ToolExecutionError`, `ToolExecutionOptions`, `ToolExecutionResult`, `ToolSet`

### Workflows

- errors: `WorkflowConflictError`, `WorkflowDefinitionMismatchError`, `WorkflowInterruptError`, `WorkflowLeaseLostError`, `WorkflowRunNotFoundError`
- types: `JsonValue`
- workflow: `CallbackWorkflowAdapter`, `GraphWorkflow`, `InMemoryWorkflowCheckpointStore`, `InMemoryWorkflowLeaseManager`, `LoopAgent`, `ParallelAgent`, `PostgresWorkflowCheckpointStore`, `PostgresWorkflowLeaseManager`, `SQLiteWorkflowCheckpointStore`, `SQLiteWorkflowLeaseManager`, `SequentialAgent`, `WORKFLOW_ADAPTER_SCHEMA_VERSION`, `WORKFLOW_CHECKPOINT_SCHEMA_VERSION`, `WorkflowAdapter`, `WorkflowAdapterCapabilities`, `WorkflowAgent`, `WorkflowBuilder`, `WorkflowCheckpoint`, `WorkflowCheckpointMigration`, `WorkflowCheckpointStatus`, `WorkflowCheckpointStore`, `WorkflowContext`, `WorkflowEdge`, `WorkflowEdgeCondition`, `WorkflowErrorPolicy`, `WorkflowExecutionLease`, `WorkflowFunctionContext`, `WorkflowFunctionExecutor`, `WorkflowFunctionResult`, `WorkflowGraph`, `WorkflowInterrupt`, `WorkflowInterruptPhase`, `WorkflowLeaseManager`, `WorkflowNodeCheckpoint`, `WorkflowNodeStatus`, `WorkflowRetryPolicy`, `WorkflowRetryPredicate`, `WorkflowRunResult`, `WorkflowRunStatus`, `WorkflowState`, `WorkflowStep`, `WorkflowStepExecutor`, `WorkflowStepExecutorRegistry`, `WorkflowStepOutcome`, `WorkflowStepRequest`, `WorkflowStepResult`, `WorkflowStepStatus`, `WorkflowStopCondition`, `WorkflowTraceEvent`, `WorkflowTransition`, `cancel_workflow`, `create_in_memory_workflow_checkpoint_store`, `create_in_memory_workflow_lease_manager`, `create_postgres_workflow_checkpoint_store`, `create_postgres_workflow_lease_manager`, `create_sqlite_workflow_checkpoint_store`, `create_sqlite_workflow_lease_manager`, `deserialize_workflow_checkpoint`, `fork_workflow`, `migrate_workflow_checkpoint`, `migrate_workflow_checkpoint_payload`, `migrate_workflow_run_checkpoint`, `resume_workflow`, `run_workflow`, `serialize_workflow_checkpoint`, `validate_workflow_expectations`, `workflow_checkpoint_from_json`, `workflow_checkpoint_to_json`, `workflow_step`

### Local persistence and catalogs

- agent: `AgentMemoryState`, `InMemoryAgentRunStore`, `SQLiteAgentRunStore`, `SummaryConfig`, `create_in_memory_agent_memory_store`, `create_in_memory_agent_run_store`, `create_in_memory_checkpoint_store`, `create_sqlite_agent_memory_store`, `create_sqlite_agent_run_store`, `create_sqlite_checkpoint_store`
- catalog: `CatalogProviderId`, `ModelApiSurface`, `ModelAvailability`, `ModelCatalog`, `ModelCatalogEntry`, `ModelPricing`, `ModelSupportEvidence`, `RecommendedUse`, `create_model_catalog`
- types: `AgentCapabilities`, `AgentSupportTier`, `ModelCapabilities`

### Realtime compatibility cohort

- agent: `AgentCancellationToken`, `AgentCheckpointEvent`, `AgentDelegationFinishEvent`, `AgentDelegationStartEvent`, `AgentErrorEvent`, `AgentFinishEvent`, `AgentGuardrailEvent`, `AgentHandoffEvent`, `AgentHandoffFailedEvent`, `AgentHandoffRequestedEvent`, `AgentHandoffResolvedEvent`, `AgentLiveEvent`, `AgentRunStartEvent`, `AgentSkillArtifactCreatedEvent`, `AgentSkillDependencyCheckEvent`, `AgentSkillExecutionFinishEvent`, `AgentSkillExecutionStartEvent`, `AgentSkillResolvedEvent`, `AgentSummaryUpdateEvent`, `AgentTextDeltaEvent`, `AgentToolCallEvent`, `AgentToolResultEvent`, `LiveAgentStreamResult`, `stream_live_agent`
- realtime: `open_websocket_connection`
- skills: `SkillArtifact`
- types: `AnyToolDefinition`, `AudioFrame`, `HostedToolClass`, `HostedToolDefinition`, `RealtimeAudioOutputEvent`, `RealtimeConnectOptions`, `RealtimeErrorEvent`, `RealtimeEvent`, `RealtimeGoAwayEvent`, `RealtimeModel`, `RealtimeResponseCompletedEvent`, `RealtimeSession`, `RealtimeSessionConfig`, `RealtimeSessionEndedEvent`, `RealtimeSessionResumptionEvent`, `RealtimeSessionStartedEvent`, `RealtimeTextDeltaEvent`, `RealtimeTokenResult`, `RealtimeToolCallEvent`, `RealtimeToolResultEvent`, `RealtimeTranscriptEvent`, `ToolChoiceName`, `ToolGuardrailStage`

Manifest notes:

- `create_deepseek`: tier-1 provider; native provider options remain beta
- `create_kimi`: tier-1 provider; native extras remain beta
- `create_meta`: tier-1 provider for the portable Muse Spark contract; native extras remain beta
- `create_qwen`: tier-1 provider; native extras remain beta
- `create_vllm`: tier-1 provider; some capabilities are model/task dependent
- `stream_live_agent`: Stable bounded live-agent runtime; provider-native live transports retain their own maturity
<!-- END GENERATED STABLE EXPORTS -->

### Stable scope notes

The Stable surface is the agent-first core contract plus the application-owned workflow orchestration primitives required to coordinate it durably. Stable workflows do not turn external effects into distributed transactions: destinations still need idempotency, fencing, an outbox, or reconciliation.

- Gateway: Additive cost controls resolve provider/model overrides before catalog prices and the deprecated provider-wide fallback. A configured ceiling fails closed on unknown pricing, while no ceiling preserves route eligibility. When the Stable `ModelCatalog` is explicitly configured, cataloged fallback scoring uses typed recommendations instead of model-name substrings, required capabilities fail closed on absent catalog metadata, and `route_decision.target_evidence` records the metadata used. Uncataloged targets retain the legacy scoring path for compatibility. `GatewayAttempt.reason` is the Stable machine-readable policy-skip/refusal field and `GatewayAttempt.error_type` is its additive typed-error companion. `GatewayConfig.on_attempt` emits one terminal payload per executed retry or skipped target; provider latency excludes observer time, and observer failures are non-authoritative.
- Gateway streams: Gateway text and object streams accept the optional `stream_buffer_size` setting on `GatewayConfig` and individual calls. The Stable default preserves full replay. A positive limit bounds stored source and terminal events. Derived object deltas and partials retain their public event shapes.
- Local agent persistence: InMemory is process-local storage for tests and demos; SQLite is durable local storage for a single host. See [local persistence guarantees](./docs/agents/durable-state.md#local-storage-guarantees).
- Application-owned model catalogs: Stable covers construction, lookup, defensive copies, metadata types, and price units/validity windows, not the truth or freshness of provider metadata.
- Normalized realtime and live-agent contracts: Use `zhivex_ai.live`; previous root and experimental imports remain aliases. See [the Stable contract](docs/agents/live-realtime.md). This promotion does not certify provider/model combinations or promote provider-native GPT-Live, Gemini model-specific extensions, Bedrock, or vLLM realtime integrations.
- Realtime compatibility cohort: The Stable realtime contract covers the public shapes and operations in the cohort above. It does not change the package Beta classifier or certify a provider release. Hosted-tool and skill types in it stabilize data envelopes, not provider-native execution or installation features.
- Workflows: Workflow semantics, checkpoint migration, and operational boundaries are documented in [docs/WORKFLOWS.md](./docs/WORKFLOWS.md). Stable classification covers the SDK contracts and built-in storage behavior; deployment-specific database, proxy, retention, authorization, and external-engine validation remain application responsibilities.

## Beta

These APIs are supported and documented, but they may still change between minor releases as the SDK matures. They are grouped by recommended import path.

<!-- BEGIN GENERATED BETA EXPORTS -->
332 root exports are Beta.

- `zhivex_ai.beta.agents`: `AGENT_RUN_STATE_SCHEMA_VERSION`, `AgentEvent`, `AgentGroupMember`, `AgentGroupMemberResult`, `AgentGroupRunResult`, `AgentTraceSegment`, `ApprovalPolicyOptions`, `ApprovalPolicyPreset`, `BudgetGuard`, `GuardrailResult`, `GuardrailTripwireTriggered`, `InputGuardrail`, `InputGuardrailRequest`, `OutputGuardrail`, `OutputGuardrailRequest`, `RedactionPolicy`, `RedactionRule`, `RunLimits`, `SafetyPolicy`, `SafetyPolicyPreset`, `ToolGuardrailResult`, `ToolGuardrailTripwireTriggered`, `ToolInputGuardrail`, `ToolInputGuardrailRequest`, `ToolOutputGuardrail`, `ToolOutputGuardrailRequest`, `agent_child_run_from_state`, `allow_all_approval_policy`, `apply_safety_policy_to_agent`, `create_approval_policy`, `create_budget_guard`, `create_redaction_policy`, `create_safety_policy`, `create_subagent_tool`, `deny_all_approval_policy`, `fail_agent_run_resume_claim`, `permission_allowlist_approval_policy`, `prepare_subagents_for_agent`, `run_agent_group`
- `zhivex_ai.beta.audio`: `AudioInput`, `PortableSpeechConfig`, `PortableTranscriptionConfig`, `SpeechModel`, `SpeechOutput`, `TranscriptionModel`, `TranscriptionOutput`, `generate_speech`, `transcribe_audio`
- `zhivex_ai.beta.foundation`: `ContentPart`, `EmbeddingPart`, `FilePart`, `GroundingSource`, `ImagePart`, `MCPServerConfig`, `MCPToolConfig`, `MessageRole`, `ModelGenerateInput`, `ParseError`, `PortableDocument`, `PortableGroundingConfig`, `PortableProviderNamespace`, `PortableRetrievalConfig`, `ProviderBundle`, `ReasoningConfig`, `RemoteHTTPToolConfig`, `StreamFinishEvent`, `StreamTextDeltaEvent`, `TextPart`, `ToolSource`, `assistant`, `create_text_message`, `remote_tool`, `system`, `text_part`, `tool_call_part`, `tool_result_part`, `user`
- `zhivex_ai.beta.middleware`: `CircuitBreakerState`, `create_cached_generate_middleware`, `create_circuit_breaker_middleware`, `create_file_generate_cache`, `create_in_memory_generate_cache`, `create_telemetry_middleware`, `wrap_language_model`
- `zhivex_ai.beta.models`: `NativeSupport`, `PortableProviderTier`, `PortableSupport`, `ProviderSupportRow`, `build_provider_support_rows`, `default_model_catalog`, `get_agent_capabilities`, `get_agent_support_tier`, `render_provider_support_markdown`
- `zhivex_ai.beta.native`: `AzureOpenAIMcpApprovalRequest`, `AzureOpenAIMcpApprovalResponse`, `AzureOpenAIMcpCall`, `AzureOpenAIMcpListTools`, `AzureOpenAIProviderData`, `AzureOpenAIResponseReference`, `BatchesClient`, `CachedContent`, `CachedContentListResult`, `CachedContentsClient`, `ContainersClient`, `ConversationsClient`, `CountTokensClient`, `CountTokensResult`, `FileSearchBatch`, `FileSearchDocument`, `FileSearchDocumentListResult`, `FileSearchOperation`, `FileSearchSearchResult`, `FileSearchStore`, `FileSearchStoreListResult`, `FileSearchStoresClient`, `FilesClient`, `GeneratedMedia`, `ImagesClient`, `ImagesResult`, `InteractionsClient`, `KIMI_OFFICIAL_TOOL_URIS`, `KimiFormulaClient`, `MediaClient`, `MediaResult`, `ModerationsClient`, `OpenAIMcpApprovalRequest`, `OpenAIMcpApprovalResponse`, `OpenAIMcpCall`, `OpenAIMcpListTools`, `OpenAIProviderData`, `OpenAIResponseReference`, `ProviderDataPart`, `ProviderFile`, `ProviderImage`, `ProviderUpload`, `ProviderUploadPart`, `ResponsesClient`, `SkillsClient`, `StreamProviderDataEvent`, `TokenCountDetail`, `UploadsClient`, `VideoOperation`, `VideoResult`, `VideosClient`, `anthropic_code_execution_tool`, `anthropic_mcp_server`, `anthropic_web_fetch_tool`, `anthropic_web_search_tool`, `azure_openai_computer_use_tool`, `azure_openai_file_search_tool`, `azure_openai_mcp_approval_response`, `azure_openai_mcp_tool`, `azure_openai_response_reference`, `azure_openai_web_search_tool`, `gemini_code_execution_tool`, `gemini_computer_use_tool`, `gemini_file_search_tool`, `gemini_google_maps_tool`, `gemini_google_search_tool`, `gemini_hosted_tool`, `gemini_url_context_tool`, `get_azure_openai_response_id`, `get_azure_openai_response_reference`, `get_hosted_tool_class`, `get_last_provider_data_part`, `get_openai_response_id`, `get_openai_response_reference`, `get_provider_data_parts`, `hosted_tool`, `is_callable_tool_definition`, `is_hosted_tool_class`, `is_hosted_tool_definition`, `kimi_formula_toolset`, `meta_hosted_tool`, `meta_tool_search_tool`, `meta_web_search_tool`, `openai_apply_patch_tool`, `openai_code_interpreter_container`, `openai_code_interpreter_tool`, `openai_computer_use_tool`, `openai_custom_tool`, `openai_custom_tool_format_grammar`, `openai_custom_tool_format_text`, `openai_domain_secret`, `openai_file_search_filter`, `openai_file_search_filter_group`, `openai_file_search_tool`, `openai_hosted_tool`, `openai_image_generation_tool`, `openai_image_mask`, `openai_inline_skill`, `openai_inline_skill_source`, `openai_local_skill`, `openai_mcp_approval_response`, `openai_mcp_tool`, `openai_namespace_tool`, `openai_network_policy_allowlist`, `openai_network_policy_disabled`, `openai_programmatic_tool_calling_tool`, `openai_response_options`, `openai_response_reference`, `openai_skill_reference`, `openai_tool_search_tool`, `openai_user_location`, `openai_web_search_tool`, `parse_azure_openai_provider_data_part`, `parse_openai_provider_data_part`, `provider_data_part`, `qwen_code_interpreter_tool`, `qwen_file_search_tool`, `qwen_hosted_tool`, `qwen_image_search_tool`, `qwen_mcp_tool`, `qwen_web_extractor_tool`, `qwen_web_search_image_tool`, `qwen_web_search_tool`, `vertex_code_execution_tool`, `vertex_computer_use_tool`, `vertex_external_search_tool`, `vertex_google_maps_tool`, `vertex_google_search_tool`, `vertex_url_context_tool`, `vertex_vertex_ai_search_tool`
- `zhivex_ai.beta.observability`: `AgentRunTreeNode`, `AgentRunTreeSnapshot`, `AgentTraceArtifact`, `AgentTraceCollector`, `AgentTraceStep`, `AgentTraceSummary`, `CostEstimate`, `HierarchicalAgentTrace`, `HierarchicalAgentTraceNode`, `OTelAgentObserver`, `TokenPricing`, `create_agent_run_tree_snapshot`, `create_agent_trace_artifact`, `create_agent_trace_collector`, `create_hierarchical_agent_trace`, `create_otel_agent_observer`, `estimate_agent_run_cost`, `estimate_token_cost`, `summarize_agent_trace`
- `zhivex_ai.beta.skills`: `InstalledSkill`, `SkillEntrypoint`, `SkillPackageManifest`, `SkillPermissions`, `SkillRegistryIndex`, `SkillRunResult`, `install_skill`, `list_installed_skills`, `load_skill_package`, `publish_skill`, `run_skill`, `validate_skill`
- `zhivex_ai.beta.ui`: `UIMessage`, `UIMessageChunk`, `UIMessageProviderDataChunk`, `UIMessageToolApprovalChunk`, `collect_ui_message`, `create_ui_message_json_response`, `create_ui_message_lines_response`, `deserialize_ui_message`, `deserialize_ui_message_chunk`, `from_ui_message`, `from_ui_messages`, `parse_ui_message_request`, `serialize_ui_message`, `serialize_ui_message_chunk`, `to_ui_message`, `to_ui_message_stream`, `to_ui_messages`
- `zhivex_ai.evals`: `AGENT_EVALUATION_ARTIFACT_SCHEMA_VERSION`, `AgentEvaluationAgentFactory`, `AgentEvaluationCase`, `AgentEvaluationCaseResult`, `AgentEvaluationCostEstimator`, `AgentEvaluationExpectations`, `AgentEvaluationExperimentResult`, `AgentEvaluationFixture`, `AgentEvaluationGate`, `AgentEvaluationGateResult`, `AgentEvaluationJudgeResult`, `AgentEvaluationMetric`, `AgentEvaluationReport`, `AgentEvaluationResult`, `AgentEvaluationScorer`, `AgentEvaluationTraceExpectationsExtractor`, `AgentEvaluationTraceMetadataExtractor`, `AgentEvaluationTraceNameExtractor`, `AgentEvaluationTracePromptExtractor`, `AgentEvaluationTrajectory`, `AgentEvaluationTrajectoryEvent`, `AgentEvaluationTrialResult`, `AgentEvaluationVariant`, `AgentEvaluationVariantResult`, `GenerateResult`, `create_agent_evaluation_dataset_from_traces`, `create_agent_evaluation_fixture`, `create_agent_evaluation_report`, `create_agent_evaluation_trajectory`, `create_mock_language_model`, `create_mock_tool`, `judge_agent_evaluation`, `run_agent_evaluation`, `run_agent_evaluation_experiment`, `run_agent_evaluation_fixture`
- `zhivex_ai.integrations.protocols`: `A2AAgentCard`, `A2AAgentExecutor`, `A2AAgentSkill`, `A2A_PROTOCOL_VERSION`, `AGUIEvent`, `HostedAgentRunOptions`, `ProtocolErrorMapper`, `ProtocolEventCallback`, `ProtocolInvocation`, `ProtocolLimits`, `ProtocolRunOptionsResolver`, `create_a2a_agent_card`, `create_a2a_app`, `stream_agent_ag_ui`, `to_ag_ui_sse_response`
- `zhivex_ai.integrations.responses`: `AgentResolver`, `InMemoryResponsesEventStore`, `ResponsesAgentHost`, `ResponsesEventStore`, `StoredResponsesRun`, `create_agent_playground_app`, `create_responses_app`
- `zhivex_ai.workflows`: `create_dbos_workflow_adapter`, `create_prefect_workflow_adapter`, `create_restate_workflow_adapter`, `create_temporal_workflow_adapter`

Manifest notes:

- `create_dbos_workflow_adapter`: beta named-engine factory; not a certified DBOS integration
- `create_prefect_workflow_adapter`: beta named-engine factory; not a certified Prefect integration
- `create_restate_workflow_adapter`: beta named-engine factory; not a certified Restate integration
- `create_temporal_workflow_adapter`: beta named-engine factory; not a certified Temporal integration
<!-- END GENERATED BETA EXPORTS -->

### Beta scope notes

- Vertex native Cloud clients: context caches, BatchPredictionJobs, Interactions, Agent Runtime/Sessions/Memory Bank, and Model Garden raw prediction/chat routes. Google Interactions is Experimental upstream. These do not expand the Stable portable model contract.
- `zhivex_ai.model_profiles`: `ModelProfile` and `with_model_profiles`. Models obtained through a profiled provider keep the stability of their underlying API.
- Shared decisions: `create_decision_model`, `decide` and their question and answer types in `zhivex_ai.decisions`. See the [decisions guide](docs/DECISIONS.md).
- Meta Model API native extensions cover Files, raw Responses, hosted tools, and multimodal/native extras. These remain Beta even though the Meta factory and the Standard `muse-spark-1.2` portable text/tool/application-supplied retrieval contract are Stable.
- Middleware helpers: `create_file_generate_cache(...)` preserves its JSON format but now publishes complete entries with same-directory atomic replacement. Corrupt, truncated, symlinked, non-regular, or incompatible entries raise a validation error; they are not cache misses. This Beta guarantee is limited to application-owned local filesystems with atomic `os.replace(...)` semantics.
- Maintained catalog snapshot `default_model_catalog`: its entries, recommendations, lifecycle, sources, capabilities, and prices may change. Construction rejects identifier collisions, catalog reads are defensive, recommendations do not imply capabilities, and the default snapshot does not constitute live certification or automatic provider discovery.
- Provider agent capability metadata remains Beta, while the returned capability types are Stable.
- First-class hosted tool model: provider-native helpers such as `anthropic_web_fetch_tool()` remain beta.
- OpenAI Programmatic Tool Calling is beta through `openai_programmatic_tool_calling_tool()` and provider-data replay of `program` / `program_output` items.
- Qwen native hosted-tool, Files, Batch, ASR, and TTS helpers exposed through `provider.native`, `provider.responses()`, `provider.files()`, and `provider.batches()`
- Kimi/Moonshot native helpers exposed through `provider.formulas()`
- General `zhivex` CLI commands for inspect, run, eval, protocol serve, and the local playground
- Named external workflow-engine factories: These dependency-free factories only label the Stable callback envelope with conservative engine capability metadata; they are not certified DBOS, Temporal, Prefect, or Restate clients, workers, schedulers, or integrations.

Beta APIs still require changelog coverage when they change, but they do not carry the same compatibility guarantees as the Stable surface. Prefer their focused namespaces in new code so the compatibility risk is visible at the import site.

The README support matrix combines runtime metadata with the versioned provider-certification policy. Its `Agent Capabilities` section is useful product guidance for hosted tools and provider-managed events, but it should be read with the same beta expectations as the APIs listed above. A `release-certified` badge is operational evidence for one exact provider target, model, operation set, wheel, commit, and workflow; it does not promote an API or a Beta provider surface to Stable.

Agent production guidance lives in [docs/AGENTS.md](./docs/AGENTS.md), [docs/OPERATIONS.md](./docs/OPERATIONS.md), [docs/OBSERVABILITY.md](./docs/OBSERVABILITY.md), and [SECURITY.md](./SECURITY.md).

## Experimental

These areas are available for evaluation, but they should not be treated as a long-term compatibility contract yet.

<!-- BEGIN GENERATED EXPERIMENTAL EXPORTS -->
6 root exports are Experimental.

- `zhivex_ai.experimental.providers`: `create_bedrock`, `create_ollama`, `create_openrouter`, `openai_local_shell_tool`, `openai_shell_environment`, `openai_shell_tool`

Manifest notes:

- `create_bedrock`: native-only provider
- `create_ollama`: compatibility provider
- `create_openrouter`: native-only provider
- `openai_local_shell_tool`: local shell execution is experimental and must be isolated by applications
- `openai_shell_tool`: shell execution is experimental and must be isolated by applications
<!-- END GENERATED EXPERIMENTAL EXPORTS -->

### Experimental scope notes

- Provider-native GPT-Live and model-specific Gemini Live extensions outside the normalized Stable runtime
- Raw provider payload escape hatches that do not map cleanly to the hosted-tool beta surface
- Non-portable provider factories are marked as `native-only` or `compatibility` in the support matrix.

Experimental areas may change faster than the rest of the SDK. Production adopters should isolate usage behind their own service layer before depending on them.

## Deprecation pattern

Stable APIs should not be removed or reclassified silently. When a stable API needs to change, first document the replacement path in this file and [VERSIONING.md](./VERSIONING.md), add a changelog entry with migration guidance, and keep the old top-level export available until a planned breaking release.

## Provider scope

The current tier-1 provider story for the stable surface is:

- OpenAI
- Anthropic
- Azure OpenAI
- Gemini
- Vertex
- Qwen
- Kimi/Moonshot
- DeepSeek
- Meta Model API
- vLLM

In this repository, tier-1 means the provider is part of the stable surface story, production API guidance, support-matrix contract checks, shared offline provider contract tests, and documented optional live smoke setup. It is a contract-level support classification, not evidence that every tier-1 provider was live-smoked for the current release SHA. Live certification is provider-, model-, operation-, and SHA-specific and should be claimed only when matching smoke evidence was recorded.

Anthropic is included in the tier-1 set for text-generation API paths. The stable factory supports direct `claude-opus-5` Messages calls with model-specific adaptive-thinking, effort, tool-loop replay, refusal, and mid-conversation system-section validation. Hosted web search/code execution and raw server-side fallback remain provider-native beta behavior; Opus 5 Web Fetch, Priority Tier, and assistant prefill are not claimed, and Bedrock remains Experimental. Embeddings, transcription, and speech remain outside the current Anthropic provider surface.

Azure OpenAI is tier-1 for the portable production surface. `create_azure_openai(...)` supports either API key authentication or Microsoft Entra ID token/provider authentication. Its native Responses, Conversations, and File Search store lifecycle clients are beta provider-specific surfaces exposed through `provider.native` / the bundle helper methods, not additions to the stable portable contract.

Qwen is tier-1 for portable text generation, streaming, structured output, callable tools, and embeddings through the current `/compatible-mode/v1` route. GA `qwen3.8-max` uses Responses for text, image, reasoning, callable/hosted tools, and streaming, with operation-aware Chat Completions fallback for native JSON Schema output, image/video `FilePart` input, and reasoning budgets. That routing is an implementation detail of the stable `create_qwen(...)` factory; its raw Responses settings, hosted-tool helpers, Files, region-dependent Batch behavior, ASR, and TTS surfaces remain beta provider-specific paths exposed through `provider.native` / bundle helper methods.

Kimi/Moonshot is tier-1 for portable text generation, streaming, structured output, and callable tools through Chat Completions. K3 `reasoning_effort`, K2 thinking controls, Files, Batch, token estimation, and Formulas remain beta provider-specific paths, and this SDK does not claim Kimi embeddings, speech, or transcription.

DeepSeek is tier-1 for portable text generation, streaming, JSON structured output, callable tools, and reasoning through its Chat Completions API. The stable factory targets `deepseek-flash` (V4.1) and the separate `deepseek-v4-pro` text contract, preserves reasoning state across tool loops, and rejects retired model IDs or incompatible thinking options before dispatch. Strict-tool and prefix beta routing plus raw `provider_options` remain provider-specific beta/experimental behavior; Flash V4.1 user-image vision remains a Beta SDK extension; files, embeddings, audio, moderation, and hosted tools are outside the Stable contract.

Meta Model API is tier-1 for the Stable `create_meta(...)` factory and Standard `muse-spark-1.2` portable text generation, streaming, structured output, callable tools, the resulting agent tool loop, and application-supplied retrieval through `PortableRetrievalConfig`. Portable retrieval injects bounded `PortableDocument` text into the request and does not invoke Meta Files, hosted search, or raw Responses. Meta accepts only `tool_choice="auto"` in this contract. Hosted-tool helpers, Files, raw Responses/continuation, hosted tools, and multimodal/native extras remain Beta. Embeddings, speech output and grounding are not claimed; transcription, Realtime, image and video generation are Beta native features. Tier-1 is contract support; release certification still requires matching evidence for the exact model, operations, artifact, and source revision.

vLLM is included in the tier-1 set for the SDK primitives backed by its OpenAI-compatible server: text generation, streaming, structured output/tools, embeddings, transcription, and realtime ASR. The guarantee is model/task-dependent: vLLM must be serving compatible generation, embedding, or ASR models for those surfaces to work, and vLLM custom endpoints such as tokenize, rerank, classify, and score are outside the stable SDK surface.

Other providers remain useful, but they should be evaluated with the support matrix and the stability level of the specific feature area in mind.

## Streaming resource ownership

Built-in `StreamTextResult`, `StreamObjectResult`, and `AgentStreamResult` results expose `aclose()` and async context management. Closing a result cancels and joins its producer; closing a single event iterator only detaches that consumer. The Stable live-agent result uses the same ownership helper.

`stream_buffer_size` accepts a positive event count or `None`. Stable defaults preserve full history (`None`). Set a finite limit, such as 4096, for request-owned production streams. Consumers whose cursor has been evicted raise `ValidationError`, including late subscribers requesting unavailable history. There is no silent event loss. `collect()` retains its final-result contract independently of subscriber retention. A limit bounds retained event count, not individual payload bytes or final output size.

DeepSeek now serves `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` with V4.1 Flash. These exact IDs remain accepted and separately cataloged as deprecated routes with replacement `deepseek-flash`. Their user-image path remains Beta in the SDK; this upstream change does not promote vision into the Stable Tier-1 cohort or add Files/Responses endpoints.

## Dependency compatibility update

Development and CI use a reviewed uv lock with independent minimum/latest range tests. Normalized realtime APIs are Stable and its default websocket transport now requires `zhivex-ai-sdk[realtime]`; core/provider imports remain available without websockets. See [dependency compatibility](./docs/DEPENDENCY_COMPATIBILITY.md) for migration and update commands.

## Qwen3.8 Omni Flash

The model-specific native multimodal integration is Beta. Existing `create_qwen`,
text/streaming, and agent contracts retain their classifications. Omni accepts mixed
image/audio/video input and produces text, with callable tools and native web search.
Native JSON Schema, speech output, and realtime are not claimed for this model.

## September 16 native extensions

Meta Spark 1.3 is a Beta model extension; Standard 1.2 remains the reviewed Stable Meta cohort. Anthropic `native.messages()` and signed on-demand compaction, OpenAI `native.agent_sessions()`, GPT Image 2.5, and Lyria 3.5 are Beta. The original `native.live()` GPT-Live extension and Gemini 3.8 Live/Extended Thinking were Experimental in that refresh; the subsequent GPT-Live WebSocket promotion is scoped below. Native JSON/event payloads preserve provider-specific shapes and do not carry the portable contract. The Stable `ModelApiSurface` type additively accepts `"live"` to distinguish GPT-Live from Realtime. That model refresh did not remove or promote existing exports; the subsequent normalized runtime promotion is described in the Stable section.

The Stable realtime namespace also exports `RealtimeSessionResumptionEvent` and
`RealtimeGoAwayEvent`, with root compatibility aliases. These data contracts were
already members of `RealtimeEvent`; explicit exports make every emitted variant
importable. A resumption notification is not automatic reconnection support.

## GPT-Live WebSocket Stable subset

The `/live/sessions` WebSocket subset now includes validated audio/context helpers and durable Agent client delegation, with bounded sends, cleanup and single-reader enforcement. This WebSocket subset is Stable after [protected exact-artifact certification](docs/releases/2026-09-19-gpt-live-protected.md), with 6/6 GPT-Live scenarios passed. WebRTC creation/fork, recording downloads, SIP, Responses-managed delegation and automatic reconnect retain their separate Experimental classification. See [the exact contract](docs/agents/gpt-live.md). No root exports change.

`vertex.native.rag()` is a Beta native Google RAG Engine client. It does not extend the Stable portable retrieval guarantee.

## Qwen3.8 LiveTranslate

The Qwen3.8 LiveTranslate native WebSocket adapter and the focused `zhivex_ai.experimental.qwen` model/session types are Beta. Normalized `zhivex_ai.live` contracts remain Stable. Provider-owned session options, speaker metadata, image input and voice cloning retain the native Beta boundary. See [scope and validation](docs/providers/qwen-live-translate.md).

## September 2026 additive contracts

`StreamTextDeltaEvent.provider_metadata` is an additive optional dictionary on the existing Stable event (default empty); it preserves OpenAI agent/phase correlation through collection. `NativeSupport.voices` and `NativeSupport.rerank` default to False and describe native capabilities only. `ModelPricing` optionally records a long-context threshold and input/output rates; conservative routing includes the highest applicable advertised rate. Existing constructor positions remain valid.

Gemini Voices types use the documented focused Beta namespace `zhivex_ai.experimental.gemini`. `provider.native.voices()`, Qwen `provider.native.rerank()`, Anthropic 5.5 native features and OpenAI hosted multi-agent remain Beta native extensions. They add no package-root exports or cross-provider guarantee. See the [refresh guide](docs/MODEL_REFRESH_2026_09_30.md) for offline evidence and scope.

## Transport errors and gateway stream limits

`ProviderConnectionError` and `ProviderResponseError` join the Stable core errors. `GatewayConfig.stream_idle_timeout_ms` is an optional additive field on the Stable gateway configuration. `FinishReason` keeps its existing values; see [VERSIONING.md](./VERSIONING.md) for the corrected mappings.

## Token usage breakdown

The Stable `TokenUsage` type adds optional `cached_input_tokens`, `cache_write_input_tokens` and `reasoning_tokens` fields. `TokenPricing` adds matching optional cache rates under its existing classification.

## Media clients

`zhivex_ai.experimental.media` is a focused Beta namespace for provider-native media clients, including OpenAI custom voices and the normalized GPT-Live session. Existing `generate_speech`, `transcribe_audio` and realtime contracts are unchanged. See the [media guide](docs/providers/media.md).

Qwen Audio, Qwen-Image and Wan video access, `QwenTasksClient` and the Qwen realtime sessions are Beta.

Meta media access, `MetaSegmentationClient`, the Meta realtime sessions, `DeepSeekToolsClient` and the DeepSeek Responses route are Beta.

`GeminiLiveSession`, Omni video through `videos()`, Lyria editing and the Azure OpenAI `images()` client are Beta. The OpenRouter and Ollama media clients are Experimental, like their providers.

## Provider factory controls

The Stable `create_gemini` factory adds the optional keyword argument `store`, and the Stable `create_anthropic` factory adds `prefix_mismatch_behavior`. Both follow the Stable compatibility policy. See the [January 1 refresh](docs/MODEL_REFRESH_2027_01_01.md#claude-thinking-block-binding).

## Recent release notes

Stable `ModelPricing` adds the optional [`per_minute`, `per_image` and `per_request`](docs/MODEL_REFRESH_2027_01_01.md#unit-pricing) fields. Bundled prices and limits remain Beta.

The [January 1 refresh](docs/MODEL_REFRESH_2027_01_01.md) preserves Stable exports. Stable `ModelCatalogEntry` adds the optional `retirement_date` field. Bundled dates and new model entries remain Beta.

The routes for [third-party Vertex models](docs/providers/vertex-partner-models.md) are Beta and add no exports.

The [model-aware Bedrock routes](docs/providers/bedrock.md) stay Experimental with the Bedrock factory and add no exports.

The [shared decisions contract](docs/DECISIONS.md) is Beta and lives in `zhivex_ai.decisions`.

The [0.32.0 release](docs/releases/0.32.0.md) preserves Stable exports and adds `ZhivexAIError`, `ProviderConnectionError` and `ProviderResponseError`. `zhivex_ai.model_profiles` and `zhivex_ai.experimental.media` are Beta. The catalog gains a `decisions` surface. Gemini Decisions, Duplex WebSocket integration and provider-hosted web tools are Beta. The existing realtime contract retains its stability level. Stable `ModelPricing` adds optional `next_pricing` and `for_date()`. Bundled rates remain Beta.

The [0.31.0 release](docs/releases/0.31.0.md) preserves the Stable exports,
workflow checkpoint schema and replay defaults. The live-agent redaction policy
remains Beta.

The [0.30.0 release](docs/releases/0.30.0.md) keeps the Stable core and
the Beta catalog snapshot. Persistent reasoning remains Beta on the native
OpenAI Responses client. OpenRouter remains Experimental.

The published 0.29.0 release adds an **Experimental**, application-owned OpenAI Responses GA
computer executor and verification wrapper in `zhivex_ai.experimental`. Existing
preview declarations remain unchanged; unhandled computer calls now fail closed.
See [computer execution contracts and limitations](docs/COMPUTER_USE.md). Publication
does not claim native computer parity across providers.

Vertex's Stable factory does not promote every addressed model or native service to
Stable. Model Garden/partner adapters, OCR/FIM, RAG and resource lifecycle clients
remain Beta. Upstream model availability and SDK integration/release certification
are separate; see the [Vertex release scope](docs/providers/vertex-readiness-audit.md).

The Stable catalog types accept optional combined context, input and output token limits and cache-write pricing. The December entries carry offline contract evidence for the operations in the [model refresh](docs/MODEL_REFRESH_2026_12_08.md).

## SDK base error

`ZhivexAIError` joins the Stable core errors as the base class of SDK errors. See [VERSIONING.md](./VERSIONING.md#sdk-base-error) for the failures that now derive from it.
