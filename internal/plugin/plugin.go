package plugin

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"ollama-cliproxyapi/internal/buildinfo"
	"ollama-cliproxyapi/internal/catalog"
	"ollama-cliproxyapi/internal/config"
	"ollama-cliproxyapi/internal/predictor"
)

// ProviderID is the single provider key served by this plugin (FR-001).
const ProviderID = "ollama"

// pluginName is the stable registration and archive identifier. It MUST
// equal the .so file name: the host derives the plugin ID from the file.
const pluginName = "ollama-cliproxyapi"

// githubRepoURL satisfies the host's validPlugin gate (host.go
// validPlugin rejects empty Metadata.GitHubRepository) and is the address a
// plugin store polls for updates, so it must be the repository this build is
// published from.
const githubRepoURL = "https://github.com/jerryhu1234/ollama-cliproxyapi"

// registerRefreshTimeout bounds ONLY the synchronous initial/reconfigure
// refreshOnce so a slow catalog cannot block host startup/reconfigure for a
// full request-timeout (default 15m). On expiry registration proceeds per
// FR-002 empty/stale semantics; the ticker retries at refresh-interval with
// the full request-timeout.
const registerRefreshTimeout = 10 * time.Second

// Manager owns dispatcher state (config snapshot, catalog manager, refresh
// loop) and routes every RPC method. Safe for concurrent HandleCall use.
type Manager struct {
	bridge *HostBridge // immutable after NewManager

	// lifeMu serializes whole register/reconfigure/shutdown sequences so
	// their stop-wait-install steps cannot interleave into orphaned tickers.
	lifeMu sync.Mutex

	mu  sync.RWMutex
	cfg config.Config
	mgr *catalog.Manager
	// pred is the usage-prediction engine; nil when disabled or between
	// lifecycles (guarded by mu).
	pred *predictor.Engine
	// stop/done manage the one background refresh goroutine; both nil
	// when no loop is running.
	stop chan struct{}
	done chan struct{}

	// labelMu guards labelCache, the account display label (email) per key
	// digest. It is separate from mu so config reads never serialize label
	// lookups on the quota/prediction hot paths.
	labelMu    sync.Mutex
	labelCache map[string]labelEntry
}

// labelEntry is one cached account identity: the bare mailbox and the display
// label derived from it. Identity changes rarely, so the TTL keeps the extra
// /api/me probe off every balance snapshot.
type labelEntry struct {
	label     string
	email     string
	fetchedAt time.Time
}

// NewManager returns a dispatcher whose outbound traffic flows through bridge.
func NewManager(bridge *HostBridge) *Manager {
	return &Manager{bridge: bridge}
}

// HandleCall dispatches one RPC method and returns envelope bytes. Handler
// failures travel inside the envelope; a recovered panic becomes a
// "plugin_error" envelope so the host process never dies with us.
func (m *Manager) HandleCall(method string, request []byte) (resp []byte, err error) {
	debugTrace("handle method=%s request_bytes=%d", method, len(request))
	defer func() {
		// Defensive: host-boundary panics are goroutine-contained (see
		// HostBridge.callWithTimeout); this guards future handler bugs.
		if r := recover(); r != nil {
			resp = ErrEnvelope("plugin_error", fmt.Sprintf("internal error handling %s", method))
			err = nil
		}
	}()
	switch method {
	case pluginabi.MethodPluginRegister, pluginabi.MethodPluginReconfigure:
		return m.handleLifecycle(request)
	case pluginabi.MethodModelStatic, pluginabi.MethodModelForAuth:
		return m.handleModels()
	case pluginabi.MethodPluginShutdown:
		return m.handleShutdown()
	case pluginabi.MethodExecutorExecute:
		debugTrace("dispatch executor.execute request_bytes=%d", len(request))
		return m.handleExecute(request)
	case pluginabi.MethodExecutorExecuteStream:
		debugTrace("dispatch executor.execute_stream request_bytes=%d", len(request))
		return m.handleExecuteStream(request)
	case pluginabi.MethodAuthIdentifier:
		return okEnvelope(map[string]string{"identifier": ProviderID}), nil
	case pluginabi.MethodAuthParse:
		var req pluginapi.AuthParseRequest
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed auth parse request body"), nil
		}
		resp, err := (authProvider{}).ParseAuth(context.Background(), req)
		if err != nil {
			return ErrEnvelope("auth_failure", err.Error()), nil
		}
		debugTrace("auth parse response provider=%s id=%s attr_api_key_present=%t storage_json_bytes=%d", resp.Auth.Provider, resp.Auth.ID, strings.TrimSpace(resp.Auth.Attributes["api_key"]) != "", len(resp.Auth.StorageJSON))
		return okEnvelope(resp), nil
	case pluginabi.MethodAuthLoginStart:
		var req struct {
			pluginapi.AuthLoginStartRequest
		}
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed auth login request body"), nil
		}
		_, err := (authProvider{}).StartLogin(context.Background(), req.AuthLoginStartRequest)
		return ErrEnvelope("unsupported", err.Error()), nil
	case pluginabi.MethodAuthLoginPoll:
		var req struct{ pluginapi.AuthLoginPollRequest }
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed auth poll request body"), nil
		}
		_, err := (authProvider{}).PollLogin(context.Background(), req.AuthLoginPollRequest)
		return ErrEnvelope("unsupported", err.Error()), nil
	case pluginabi.MethodAuthRefresh:
		var req struct{ pluginapi.AuthRefreshRequest }
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed auth refresh request body"), nil
		}
		resp, err := (authProvider{}).RefreshAuth(context.Background(), req.AuthRefreshRequest)
		if err != nil {
			return ErrEnvelope("auth_failure", err.Error()), nil
		}
		return okEnvelope(resp), nil
	case pluginabi.MethodQuotaIdentifier:
		return okEnvelope(map[string]string{"identifier": ProviderID}), nil
	case pluginabi.MethodQuotaDescribe:
		var req pluginapi.QuotaDescribeRequest
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed quota describe request body"), nil
		}
		resp, err := newQuotaProvider(m, "").DescribeQuota(context.Background(), req)
		if err != nil {
			return ErrEnvelope("quota_failure", err.Error()), nil
		}
		return okEnvelope(resp), nil
	case pluginabi.MethodQuotaFetch:
		var req struct {
			pluginapi.QuotaFetchRequest
			HostCallbackID string `json:"host_callback_id,omitempty"`
		}
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed quota fetch request body"), nil
		}
		resp, err := newQuotaProvider(m, req.HostCallbackID).FetchQuota(context.Background(), req.QuotaFetchRequest)
		if err != nil {
			return ErrEnvelope("quota_failure", err.Error()), nil
		}
		return okEnvelope(resp), nil
	case pluginabi.MethodQuotaReset:
		var req struct {
			pluginapi.QuotaResetRequest
			HostCallbackID string `json:"host_callback_id,omitempty"`
		}
		if json.Unmarshal(request, &req) != nil {
			return ErrEnvelope("invalid_request", "malformed quota reset request body"), nil
		}
		resp, err := newQuotaProvider(m, req.HostCallbackID).ResetQuota(context.Background(), req.QuotaResetRequest)
		if err != nil {
			return ErrEnvelope("unsupported", err.Error()), nil
		}
		return okEnvelope(resp), nil
	case pluginabi.MethodManagementRegister:
		return m.registerManagement(request)
	case pluginabi.MethodManagementHandle:
		return m.handleManagement(request)
	case pluginabi.MethodExecutorIdentifier:
		return okEnvelope(map[string]string{"identifier": ProviderID}), nil
	case pluginabi.MethodExecutorCountTokens:
		return notImplementedEnvelope(
			"executor.count_tokens has no Ollama equivalent"), nil
	case pluginabi.MethodExecutorHTTPRequest:
		return notImplementedEnvelope(fmt.Sprintf(
			"%s endpoint is not supported by ollama", pluginabi.MethodExecutorHTTPRequest)), nil
	default:
		return ErrEnvelope("unknown_method", "unknown method: "+method), nil
	}
}

// lifecycleRequest mirrors rpcLifecycleRequest: config_yaml is base64.
// The request's schema_version is decoded-and-ignored; registration echoes
// registeredSchemaVersion (pinned to the contract this plugin implements).
type lifecycleRequest struct {
	ConfigYAML []byte `json:"config_yaml"`
}

type capabilities struct {
	ModelProvider         bool                         `json:"model_provider"`
	AuthProvider          bool                         `json:"auth_provider"`
	Executor              bool                         `json:"executor"`
	ExecutorModelScope    pluginapi.ExecutorModelScope `json:"executor_model_scope,omitempty"`
	ExecutorInputFormats  []string                     `json:"executor_input_formats,omitempty"`
	ExecutorOutputFormats []string                     `json:"executor_output_formats,omitempty"`
	ManagementAPI         bool                         `json:"management_api"`
	QuotaProvider         bool                         `json:"quota_provider"`
}

// registeredSchemaVersion pins the registration contract to schema 6 rather
// than following pluginabi.SchemaVersion, which jumped 6→10 in the v8 SDK.
// The v8 host accepts any plugin schema ≤ its own and degrades gracefully, so
// staying at 6 keeps the exact host negotiation semantics this plugin was
// built and tested against. Every schema 7–10 gate (omit-body flags, byte-range
// body patching, multi-provider models, multi-auth providers) is a capability
// this plugin does not declare, so nothing below 10 is lost.
const registeredSchemaVersion = 6

type registrationResult struct {
	SchemaVersion uint32             `json:"schema_version"`
	Metadata      pluginapi.Metadata `json:"metadata"`
	Capabilities  capabilities       `json:"capabilities"`
}

func registrationEnvelope() []byte {
	formats := []string{"openai", "claude", "openai-response"}
	return okEnvelope(registrationResult{
		SchemaVersion: registeredSchemaVersion,
		Metadata: pluginapi.Metadata{
			Name:             pluginName,
			Version:          buildinfo.Version,
			Author:           pluginName,
			GitHubRepository: githubRepoURL,
			ConfigFields:     []pluginapi.ConfigField{},
		},
		Capabilities: capabilities{
			ModelProvider:         true,
			AuthProvider:          true,
			Executor:              true,
			ExecutorModelScope:    pluginapi.ExecutorModelScopeOAuth,
			ExecutorInputFormats:  formats,
			ExecutorOutputFormats: formats,
			ManagementAPI:         true,
			QuotaProvider:         true,
		},
	})
}

func (m *Manager) registerManagement(request []byte) ([]byte, error) {
	var req struct {
		Plugin           pluginapi.Metadata `json:"Plugin"`
		BasePath         string             `json:"BasePath"`
		ResourceBasePath string             `json:"ResourceBasePath"`
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return ErrEnvelope("invalid_request", "malformed management registration request body"), nil
	}
	return okEnvelope(struct {
		Routes []struct {
			Method string `json:"method"`
			Path   string `json:"path"`
		} `json:"routes"`
		Resources []struct {
			Path        string `json:"path"`
			Menu        string `json:"menu"`
			Description string `json:"description"`
		} `json:"resources"`
	}{
		Routes: []struct {
			Method string `json:"method"`
			Path   string `json:"path"`
		}{
			{Method: "POST", Path: "/plugins/" + pluginName + "/quota-usage"},
			{Method: "POST", Path: "/plugins/" + pluginName + "/prediction"},
		},
		Resources: []struct {
			Path        string `json:"path"`
			Menu        string `json:"menu"`
			Description string `json:"description"`
		}{
			{Path: "/quota", Menu: "Ollama Quota", Description: "View Ollama balance and usage."},
			{Path: "/prediction", Menu: "Ollama Usage Prediction", Description: "Project Ollama balance exhaustion and fleet capacity."},
		},
	}), nil
}

func (m *Manager) handleManagement(request []byte) ([]byte, error) {
	var req struct {
		pluginapi.ManagementRequest
		HostCallbackID string `json:"host_callback_id,omitempty"`
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return ErrEnvelope("invalid_request", "malformed management request body"), nil
	}
	resp, err := m.HandleManagement(context.Background(), req.ManagementRequest)
	if err != nil {
		return ErrEnvelope("management_failure", err.Error()), nil
	}
	return okEnvelope(resp), nil
}

// handleLifecycle implements plugin.register / plugin.reconfigure: load
// config, refresh the catalog once, publish state, restart the refresh
// loop. Registration succeeds even when the initial refresh fails (FR-002).
func (m *Manager) handleLifecycle(request []byte) ([]byte, error) {
	var req lifecycleRequest
	if err := json.Unmarshal(request, &req); err != nil {
		return ErrEnvelope("invalid_request", "malformed lifecycle request body"), nil
	}
	cfg, err := config.Load(req.ConfigYAML)
	if err != nil {
		debugTrace("lifecycle config_error=%s", err.Error())
		return ErrEnvelope("invalid_config", err.Error()), nil
	}
	m.lifeMu.Lock()
	defer m.lifeMu.Unlock()
	debugTrace("lifecycle config_loaded key_count=%d prefix_enabled=%t prefix=%s", len(cfg.APIKeys), cfg.ModelPrefix.Enabled, cfg.ModelPrefix.Value)
	ctx, cancel := context.WithTimeout(context.Background(), registerRefreshTimeout)
	defer cancel()
	if err := m.materializeAuthRecords(ctx, cfg); err != nil {
		return ErrEnvelope("auth_materialization_failed", err.Error()), nil
	}
	m.reportOrphanedAuthRecords(ctx, cfg)
	// A nil *HostBridge must not enter the interface as a typed nil, or
	// catalog's nil-client guard never fires and Refresh panics inside Do.
	var client catalog.HostClient
	if m.bridge != nil {
		client = m.bridge
	}
	mgr := catalog.New(cfg, client)
	refreshErr := refreshOnce(context.Background(), mgr, m.bridge, registerRefreshTimeout, cfg)
	debugTrace("lifecycle refresh_complete model_count=%d refresh_error=%t", len(mgr.Models()), refreshErr != nil)

	// Retire any running loop and wait for its exit outside m.mu: a mid-refresh
	// tick must never stall readers holding RLock (F4). lifeMu keeps the
	// stop-wait-install sequence atomic against other lifecycles.
	if oldDone := m.closeStop(); oldDone != nil {
		<-oldDone
	}

	m.mu.Lock()
	m.cfg = cfg
	// FR-002 stale-while-unavailable: a failed refresh must neither wipe a
	// non-empty previous snapshot nor keep the OLD manager, whose stored cfg
	// would pin the old base-url/catalog-url/protocols/prefix so ticks
	// fetched the old URL with the new config's keys forever (F5). The NEW
	// manager is adopted unconditionally; when a previous snapshot exists
	// AND the NEW config keeps stale-while-unavailable enabled, it is
	// seeded into the new one, so serving is unchanged until the next
	// successful tick refreshes against the NEW config. Under fail-closed
	// (stale-while-unavailable:false) no seed happens — same as the ticker
	// failure path — so a reconfigure during an outage serves nothing until
	// a refresh succeeds, honoring the operator's policy on BOTH paths.
	if refreshErr != nil && cfg.Catalog.StaleWhileUnavailable && m.mgr != nil && len(m.mgr.Models()) > 0 {
		mgr.SeedFrom(m.mgr)
	}
	m.mgr = mgr
	stop, done := make(chan struct{}), make(chan struct{})
	m.stop, m.done = stop, done
	interval := cfg.Catalog.RefreshInterval
	m.mu.Unlock()

	m.startRefreshLoop(cfg, mgr, interval, stop, done)

	// Usage predictor (plan §7): the engine swaps for the new config here —
	// after the refresh loop settles so their starts interleave cleanly.
	// The retired engine stops with a bounded join; its final flush runs
	// once its loops have exited, before the swap below returns.
	pred := m.buildPredictor(context.Background(), cfg)
	if old := m.swapPredictor(pred); old != nil {
		old.Stop()
		old.WaitStopped(predictorStopTimeout)
	}
	if pred != nil {
		pred.Start()
	}
	return registrationEnvelope(), nil
}

// authKeyHash is the non-secret digest that identifies one config key. It is
// independent of config ordering, which is what keeps the records derived from
// it idempotent across restarts.
func authKeyHash(key string) string {
	digest := sha256.Sum256([]byte(key))
	return hex.EncodeToString(digest[:])
}

// authRecordIDFromHash and authFileNameFromHash are the runtime auth ID and the
// auth file name for one key digest. Both derive from the digest alone so every
// producer agrees without recomputing it.
func authRecordIDFromHash(hash string) string { return ProviderID + "-key-" + hash }
func authFileNameFromHash(hash string) string { return authRecordIDFromHash(hash) + ".json" }

// reportOrphanedAuthRecords surfaces the dead-credential surface (L0
// diagnostic, ported from the CommandCode plugin's eb6fccb audit): the host
// routes requests to every materialized auth entry — the executor takes the
// upstream key from the selected auth's attributes, not from config — so a
// config-removed key's file keeps being a routeable credential until an
// operator deletes it by hand. There is no host.auth.delete ABI yet, so this
// is report-only: once per lifecycle, files following this provider's
// naming pattern whose digest is not in the config are logged by digest
// (digest-only fields, FR-011). Best-effort: AuthList failure is skipped
// silently, never blocking the lifecycle.
func (m *Manager) reportOrphanedAuthRecords(ctx context.Context, cfg config.Config) {
	if m.bridge == nil || (ctx != nil && ctx.Err() != nil) {
		return
	}
	entries, err := m.bridge.AuthList(ctx)
	if err != nil {
		return
	}
	current := make(map[string]struct{}, len(cfg.APIKeys))
	for _, k := range cfg.APIKeys {
		current[authFileNameFromHash(authKeyHash(k.Value))] = struct{}{}
	}
	namePrefix := ProviderID + "-key-"
	orphans := make([]string, 0, 1)
	for _, entry := range entries {
		name := strings.TrimSpace(entry.Name)
		if !strings.HasPrefix(name, namePrefix) || !strings.HasSuffix(name, ".json") {
			continue // foreign-provider or patternless entries are not ours
		}
		if _, ok := current[name]; ok {
			continue
		}
		orphans = append(orphans,
			strings.TrimSuffix(strings.TrimPrefix(name, namePrefix), ".json"))
	}
	if len(orphans) == 0 {
		return
	}
	_ = m.bridge.Log("warn",
		"orphaned ollama auth files: keys removed from config still materialized as routeable credentials; operator delete or tombstone pending",
		map[string]any{"digests": strings.Join(orphans, ", ")})
}

// materializeAuthRecords makes CPA-visible auth files idempotently. Existing
// records are discovered through CPA so their host-managed metadata is never
// overwritten. The full key digest is non-secret and independent of config
// ordering. The host ABI has no delete/disable callback, so removed keys remain
// stale records and are not claimed as removed.
func (m *Manager) materializeAuthRecords(ctx context.Context, cfg config.Config) error {
	if m.bridge == nil {
		return nil
	}
	entries, err := m.bridge.AuthList(ctx)
	if err != nil {
		return fmt.Errorf("list existing auth records: %w", err)
	}
	existing := make(map[string]struct{}, len(entries)*2)
	for _, entry := range entries {
		if name := strings.TrimSpace(entry.Name); name != "" {
			existing[name] = struct{}{}
		}
		if id := strings.TrimSpace(entry.ID); id != "" {
			existing[id] = struct{}{}
		}
	}
	// attempts counts keys that needed a save this round; registration fails
	// only when every such save failed (see the loop's per-key rationale).
	var attempts, failures int
	for _, key := range cfg.APIKeys {
		hash := authKeyHash(key.Value)
		id := authRecordIDFromHash(hash)
		name := authFileNameFromHash(hash)
		if _, ok := existing[id]; ok {
			continue
		}
		if _, ok := existing[name]; ok {
			continue
		}
		record, err := json.Marshal(struct {
			Type   string `json:"type"`
			ID     string `json:"id"`
			Label  string `json:"label"`
			APIKey string `json:"api_key"`
		}{
			Type: ProviderID, ID: id, Label: "Ollama credential " + hash, APIKey: key.Value,
		})
		if err != nil {
			return fmt.Errorf("build auth record")
		}
		// Per-key best-effort: one poisoned or host-failing key must not fail
		// the whole registration — that advertises NO models at all, so every
		// healthy credential becomes unusable too. Log and keep going;
		// registration still fails (as before) only when EVERY key fails,
		// which means the auth store itself is unusable.
		attempts++
		if err := m.bridge.AuthSave(ctx, pluginapi.HostAuthSaveRequest{
			Name: name, JSON: record,
		}); err != nil {
			failures++
			_ = m.bridge.Log("warn", "auth record materialization failed for key",
				map[string]any{"target": name, "error": err.Error()})
			continue
		}
		existing[id] = struct{}{}
		existing[name] = struct{}{}
		debugTrace("auth materialized id=%s file=%s", id, name)
	}
	if attempts > 0 && failures == attempts {
		return fmt.Errorf("all %d auth record saves failed", attempts)
	}
	return nil
}

// handleModels implements model.static / model.for_auth (FR-003): the last
// good catalog snapshot mapped to wire ModelInfos; empty catalog yields an
// empty slice, not an error.
func (m *Manager) handleModels() ([]byte, error) {
	m.mu.RLock()
	mgr := m.mgr
	m.mu.RUnlock()
	models := make([]pluginapi.ModelInfo, 0)
	if mgr != nil {
		for _, rec := range mgr.Models() {
			models = append(models, pluginapi.ModelInfo{
				ID:                        rec.PublicID,
				Object:                    "model",
				OwnedBy:                   ProviderID,
				DisplayName:               rec.DisplayName,
				ContextLength:             rec.ContextLimit,
				MaxCompletionTokens:       rec.OutputLimit,
				SupportedInputModalities:  rec.InputModes,
				SupportedOutputModalities: rec.OutputModes,
				Thinking:                  rec.Thinking,
			})
		}
	}
	return okEnvelope(pluginapi.ModelResponse{Provider: ProviderID, Models: models}), nil
}

// shutdownDrainTimeout bounds how long handleShutdown waits for orphaned
// host-callback goroutines (timed-out callbacks and their abandon/drain
// cleanup) to finish before returning. Package var so tests can shrink it.
var shutdownDrainTimeout = 15 * time.Second

// handleShutdown stops the refresh loop, drains orphaned host callbacks,
// and clears state. The drain matters on Unix: the SDK loader frees host_api
// and dlclose's the plugin immediately after this export returns
// (loader_unix.go), so a goroutine still calling into the host would crash
// the process — see COMPATIBILITY.md limitations.
func (m *Manager) handleShutdown() ([]byte, error) {
	m.lifeMu.Lock()
	defer m.lifeMu.Unlock()
	oldDone := m.closeStop()
	if oldDone != nil {
		<-oldDone
	}
	// Predictor engine: stop and JOIN before the bridge drain — its fetches
	// hold host-callback in-flight counts and every goroutine must have
	// exited (with a final flush) before the drain window starts.
	m.stopPredictor()
	if m.bridge != nil && !m.bridge.WaitForInFlight(shutdownDrainTimeout) {
		// Non-Windows unload during this residual window can crash the
		// host; the warn makes the stall visible without blocking forever.
		_ = m.bridge.Log("warn", "shutdown proceeding with host callbacks still in flight", nil)
	}
	m.mu.Lock()
	m.cfg, m.mgr = config.Config{}, nil
	m.mu.Unlock()
	return okEnvelope(struct{}{}), nil
}

// startRefreshLoop spawns the single background ticker goroutine over the
// caller-supplied stop/done pair (already stored under m.mu) and the served
// catalog manager. The loop captures its own cfg/mgr/bridge snapshot so
// it never contends on m.mu; reconfigure swaps state and restarts the loop.
func (m *Manager) startRefreshLoop(cfg config.Config, mgr *catalog.Manager, interval time.Duration, stop, done chan struct{}) {
	// F4: tick refresh contexts derive from stopCtx so close(stop) aborts
	// an in-flight Refresh immediately instead of leaving lifeMu held until
	// the old config's request-timeout expires. The watcher goroutine is
	// required because the loop body blocks inside refreshOnce while a tick
	// runs and cannot select on stop itself.
	stopCtx, cancel := context.WithCancel(context.Background())
	go func() {
		<-stop
		cancel()
	}()
	go func() {
		ticker := time.NewTicker(interval)
		defer close(done)
		defer ticker.Stop()
		defer cancel()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				func() {
					defer func() {
						// CGO bridge calls can panic; a tick must never
						// take the host process down.
						if r := recover(); r != nil && m.bridge != nil {
							_ = m.bridge.Log("error", "catalog refresh panicked", nil)
						}
					}()
					refreshOnce(stopCtx, mgr, m.bridge, cfg.RequestTimeout, cfg)
				}()
			}
		}
	}()
}

// closeStop signals a running loop to exit and clears the stop/done pair.
// It returns the loop's done channel — nil when no loop was running — and
// the CALLER waits on it after this returns, never while holding m.mu (F4).
func (m *Manager) closeStop() chan struct{} {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.stop == nil {
		return nil
	}
	done := m.done
	close(m.stop)
	m.stop, m.done = nil, nil
	return done
}

// refreshOnce runs one bounded catalog refresh. Catalog refresh is not a
// client request, so it has no client selection, rotation, cooldown, or retry
// state — but it does fail over across EVERY configured key: one revoked or
// regionally-invalid key must not pin the catalog (and therefore the whole
// model list) to death while the others are healthy. First success wins; each
// per-key failure logs its own warn (the catalog package's error text is a
// redacted category label, never key material — FR-011). parent
// bounds-and-cancels the attempt: the lifecycle path passes
// context.Background() plus registerRefreshTimeout; ticker ticks pass the
// loop's stop-derived context plus the full request-timeout, so close(stop)
// aborts an in-flight tick (F4). On total failure it logs a warn via host.log.
func refreshOnce(parent context.Context, mgr *catalog.Manager, bridge *HostBridge, timeout time.Duration, cfg config.Config) error {
	// Fallback: configured materialization input is catalog-only; CPA client
	// authentication remains owned by its AuthProvider and CPA.
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	// Local guard: config validation already requires at least one key, but
	// that is a cross-package invariant and indexing [0] here would panic if
	// a future caller builds Config directly.
	if len(cfg.APIKeys) == 0 {
		err := fmt.Errorf("catalog refresh failed: no api keys configured")
		if bridge != nil {
			_ = bridge.Log("warn", "catalog refresh failed", map[string]any{"error": err.Error()})
		}
		return err
	}
	var err error
	for _, key := range cfg.APIKeys {
		if err = mgr.Refresh(ctx, key.Value); err == nil {
			break
		}
		if bridge != nil && len(cfg.APIKeys) > 1 {
			_ = bridge.Log("warn", "catalog refresh failed with key; trying next configured key",
				map[string]any{"error": err.Error()})
		}
	}
	if err != nil {
		if bridge != nil {
			_ = bridge.Log("warn", "catalog refresh failed", map[string]any{"error": err.Error()})
		}
		return err
	}
	// FR-010: surface normalization diagnostics with the post-refresh log.
	warnings := mgr.Warnings()
	if uns := mgr.Unsupported(); len(uns) > 0 {
		parts := make([]string, len(uns))
		for i, u := range uns {
			parts[i] = fmt.Sprintf("%q: %s", u.UpstreamID, u.Reason)
		}
		fields := map[string]any{"models": strings.Join(parts, ", ")}
		if len(warnings) > 0 {
			fields["warnings"] = strings.Join(warnings, "; ")
		}
		logBridgeWarn(bridge, "unsupported models excluded from routable catalog", fields)
	} else if len(warnings) > 0 {
		logBridgeWarn(bridge, "catalog normalization warnings",
			map[string]any{"warnings": strings.Join(warnings, "; ")})
	}
	return nil
}

// logBridgeWarn emits a host.log warn, tolerating the nil bridge the
// lifecycle deliberately supports.
func logBridgeWarn(bridge *HostBridge, message string, fields map[string]any) {
	if bridge == nil {
		return
	}
	_ = bridge.Log("warn", message, fields)
}

func okEnvelope(result any) []byte {
	raw, _ := json.Marshal(result)
	out, _ := json.Marshal(pluginabi.Envelope{OK: true, Result: raw})
	return out
}

func ErrEnvelope(code, message string) []byte {
	out, _ := json.Marshal(pluginabi.Envelope{OK: false, Error: &pluginabi.Error{Code: code, Message: message}})
	return out
}

// notImplementedEnvelope renders an optional-capability refusal as the host's
// dedicated "not_implemented" code rather than errclass.ClassUnsupported.
// Only ErrorCodeNotImplemented is in v8's cooldown-exempt whitelist: a plugin
// that cannot count tokens would otherwise have its credential (and the model
// behind it) marked unavailable for a capability it never claimed. The
// message stays human-readable for the client; errclass.ToEnvelopeError is
// deliberately bypassed because it always maps a Class onto its wire code.
func notImplementedEnvelope(message string) []byte {
	out, _ := json.Marshal(pluginabi.Envelope{OK: false, Error: &pluginabi.Error{
		Code:    pluginabi.ErrorCodeNotImplemented,
		Message: message,
	}})
	return out
}
