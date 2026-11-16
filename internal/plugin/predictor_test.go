package plugin

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"ollama-cliproxyapi/internal/config"
	"ollama-cliproxyapi/internal/predictor"
)

func TestPredictorManagementWithoutEngine(t *testing.T) {
	m := NewManager(nil)
	resp, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	var got predictor.Response
	if err := json.Unmarshal(resp.Body, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Accounts) != 0 {
		t.Fatalf("accounts = %+v", got.Accounts)
	}
	fleet, ok := got.ByType["ollama"]
	if !ok || fleet.TotalAccounts != 0 || fleet.Risk != "" {
		t.Fatalf("fleet = %+v", fleet)
	}
	// D10 visibility: the disabled engine must still say so on the page.
	if got.Persistence == nil || got.Persistence.State != predictor.PersistOff {
		t.Fatalf("persistence = %+v, want off for the disabled engine", got.Persistence)
	}
}

// TestPredictorPeersDecorated pins the P3b contract: configured
// peer-plugins reach /prediction responses trimmed, deduped and
// self-excluded, so the page's cross-type tab has a discovery fallback
// when the management plugin list is unavailable.
func TestPredictorPeersDecorated(t *testing.T) {
	m := NewManager(nil)
	yamlBytes := lifecycleRequestBody(testValidYAML +
		"predictor:\n" +
		"  data-dir: off\n" +
		"  peer-plugins:\n" +
		"    - \" ollama-cliproxyapi \"\n" +
		"    - commandcode-go-cliproxyapi\n" +
		"    - commandcode-go-cliproxyapi\n")
	if _, err := m.HandleCall(pluginabi.MethodPluginRegister, yamlBytes); err != nil {
		t.Fatal(err)
	}
	defer func() { _, _ = m.HandleCall(pluginabi.MethodPluginShutdown, []byte(`{}`)) }()

	resp, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	var got predictor.Response
	if err := json.Unmarshal(resp.Body, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Peers) != 1 || got.Peers[0] != "commandcode-go-cliproxyapi" {
		t.Fatalf("peers = %+v, want only the deduped, self-excluded sibling", got.Peers)
	}
}

func TestPredictorResourceServed(t *testing.T) {
	m := NewManager(nil)
	resp, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodGet,
		Path:   "/v0/resource/plugins/" + pluginName + "/prediction",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Body) == 0 {
		t.Fatal("prediction page is empty")
	}
}

func TestPredictorManagementUnknownPath(t *testing.T) {
	m := NewManager(nil)
	resp, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/no-such-route",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d", resp.StatusCode)
	}
}

// TestPredictorLifecycle pins the D1 wiring: register builds and starts the
// engine (unless disabled), the store view answers management POSTs with
// zero upstream traffic, and shutdown clears the engine. Upstream silence
// is the hermetic guarantee: the first sample waits a full interval
// (default 10m), far beyond any test lifetime.
func TestPredictorLifecycle(t *testing.T) {
	f := &fakeCaller{}
	m := NewManager(NewHostBridge(f.call))

	// Explicitly disabled → no engine, snapshot stays empty-shaped.
	if _, err := m.HandleCall(pluginabi.MethodPluginRegister, lifecycleRequestBody(testValidYAML+"predictor:\n  enabled: false\n")); err != nil {
		t.Fatal(err)
	}
	if m.currentPredictor() != nil {
		t.Fatal("engine must be nil when disabled")
	}
	if _, err := m.HandleCall(pluginabi.MethodPluginShutdown, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}

	// Default-enabled: engine installs and starts; data-dir off keeps the
	// test hermetic against the developer's real home history file.
	if _, err := m.HandleCall(pluginabi.MethodPluginRegister, lifecycleRequestBody(testValidYAML+"predictor:\n  data-dir: off\n")); err != nil {
		t.Fatal(err)
	}
	pred := m.currentPredictor()
	if pred == nil {
		t.Fatal("engine missing when enabled by default")
	}
	time.Sleep(30 * time.Millisecond)
	// Catalog refresh legitimately rides host.http.do; the predictor's own
	// budget must stay untouched until its first (10m-away) sample.
	if calls := f.callsOf(pluginabi.MethodHostHTTPDo); predictorFetches(calls) > 0 {
		t.Fatalf("register/snapshot triggered predictor upstream calls")
	}
	keyID, _ := quotaIdentity(testKey)

	// Store view: one account card, no windows yet (never sampled).
	resp, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	var got predictor.Response
	if err := json.Unmarshal(resp.Body, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Accounts) != 1 || got.Accounts[0].KeyID != keyID {
		t.Fatalf("accounts = %+v", got.Accounts)
	}
	fleet, ok := got.ByType["ollama"]
	if !ok || fleet.TotalAccounts != 1 || fleet.ActiveAccounts != 0 {
		t.Fatalf("fleet = %+v", fleet)
	}

	// Manual refresh is accepted and queued (in-budget; sampled by the loop
	// later — zero synchronous upstream traffic).
	if _, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{"refresh":true,"key_id":"` + keyID + `"}`),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{"refresh":true,"key_id":"ghost"}`),
	}); err != nil {
		t.Fatal(err)
	}

	// Invalid deadlines are rejected before touching the engine.
	resp, err = m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{"deadline":"not-a-time"}`),
	})
	if err != nil || resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("bad deadline: %d %v", resp.StatusCode, err)
	}
	past := time.Now().UTC().Add(-time.Hour).Format(time.RFC3339)
	resp, err = m.HandleManagement(context.Background(), pluginapi.ManagementRequest{
		Method: http.MethodPost,
		Path:   "/v0/management/plugins/" + pluginName + "/prediction",
		Body:   []byte(`{"deadline":"` + past + `"}`),
	})
	if err != nil || resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("past deadline: %d %v", resp.StatusCode, err)
	}

	// Shutdown stops and clears the engine.
	if _, err := m.HandleCall(pluginabi.MethodPluginShutdown, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	if m.currentPredictor() != nil {
		t.Fatal("engine must be cleared at shutdown")
	}
	if calls := f.callsOf(pluginabi.MethodHostHTTPDo); predictorFetches(calls) > 0 {
		t.Fatalf("lifecycle produced predictor upstream calls")
	}
}

// The prediction view carries the same account identity as the quota card:
// the email probe is shared through the manager cache, so a single /api/me
// call labels every snapshot until it expires.
func TestPredictorSnapshotUsesAccountEmail(t *testing.T) {
	const key = "predictor-email-secret"
	f := &fakeCaller{responder: func(method string, payload []byte) ([]byte, error) {
		if method != pluginabi.MethodHostHTTPDo {
			return hostOK(map[string]any{}), nil
		}
		var wire struct {
			Method string `json:"method"`
			URL    string `json:"url"`
		}
		if err := json.Unmarshal(payload, &wire); err != nil {
			t.Fatalf("decode host request: %v", err)
		}
		switch {
		case wire.Method == http.MethodPost && wire.URL == "https://quota.test/api/me":
			return hostOK(pluginapi.HTTPResponse{StatusCode: http.StatusOK, Body: []byte(`{"email":"predictor@example.test"}`)}), nil
		case wire.Method == http.MethodGet && wire.URL == "https://quota.test/api/balance":
			return hostOK(pluginapi.HTTPResponse{StatusCode: http.StatusOK, Body: []byte(`{"included":{"balance_usd":1,"allowance_usd":2}}`)}), nil
		case wire.Method == http.MethodGet && strings.HasPrefix(wire.URL, "https://quota.test/api/usage?"):
			return hostOK(pluginapi.HTTPResponse{StatusCode: http.StatusOK, Body: []byte(`{}`)}), nil
		}
		t.Fatalf("unexpected URL %q method %q", wire.URL, wire.Method)
		return nil, nil
	}}
	m := NewManager(NewHostBridge(f.call))
	m.cfg = config.Config{BaseURL: "https://quota.test", RequestTimeout: time.Second}
	snap, err := m.fetchPredictorSnapshot(context.Background(), key)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Label != "predictor@example.test" {
		t.Fatalf("snapshot label = %q", snap.Label)
	}
}

// predictorFetches counts bridge calls aimed at the Ollama account API
// (the predictor's only upstream surface), ignoring catalog refreshes.
func predictorFetches(calls []capturedCall) int {
	n := 0
	for _, c := range calls {
		var wire map[string]any
		if err := json.Unmarshal(c.payload, &wire); err != nil {
			continue
		}
		if url, ok := wire["url"].(string); ok && strings.Contains(url, "/api/balance") {
			n++
		}
		if url, ok := wire["url"].(string); ok && strings.Contains(url, "/api/usage") {
			n++
		}
	}
	return n
}

// TestBuildPredictorSeedsAccountEmailLabels pins the wiring the restart page
// shows: mailboxes already synced into the auth files must reach the engine's
// key refs, not be discarded on a fresh predictorKeys(cfg) recomputation.
func TestBuildPredictorSeedsAccountEmailLabels(t *testing.T) {
	f := &fakeCaller{responder: func(method string, payload []byte) ([]byte, error) {
		if method == pluginabi.MethodHostAuthList {
			return hostOK(hostAuthListResponse{Files: []pluginapi.HostAuthFileEntry{{
				Name:  authFileNameFromHash(authKeyHash(testKey)),
				ID:    authRecordIDFromHash(authKeyHash(testKey)),
				Email: "seeded@example.test",
			}}}), nil
		}
		return hostOK(map[string]any{}), nil
	}}
	m := NewManager(NewHostBridge(f.call))
	m.cfg = config.Config{
		APIKeys:   []config.APIKey{{Value: testKey}},
		Predictor: config.Predictor{Enabled: true},
	}
	engine := m.buildPredictor(context.Background(), m.cfg)
	if engine == nil {
		t.Fatal("engine nil")
	}
	keys := engine.Keys()
	if len(keys) != 1 || keys[0].Label != "seeded@example.test" {
		t.Fatalf("seeded labels = %+v, want one key labeled seeded@example.test", keys)
	}
}
