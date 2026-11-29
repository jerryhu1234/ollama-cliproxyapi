package plugin

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"ollama-cliproxyapi/internal/config"
)

func orphanTestConfig(t *testing.T, key string) config.Config {
	t.Helper()
	cfg, err := config.Load([]byte("api-keys:\n  - value: " + key + "\n"))
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	return cfg
}

// TestReportOrphanedAuthRecordsDigests pins the L0 dead-credential diagnostic
// (CommandCode eb6fccb port): files following this provider's auth naming
// pattern that are not backed by a current config key must be reported once
// per lifecycle, by digest only (FR-011), while current keys and
// foreign-provider entries stay silent.
func TestReportOrphanedAuthRecordsDigests(t *testing.T) {
	current := authFileNameFromHash(authKeyHash("sk-current"))
	foreign := "someotherprovider-key-deadbeef.json"
	orphan := authFileNameFromHash(authKeyHash("sk-removed"))

	f := &fakeCaller{}
	f.mu.Lock()
	f.authFiles = map[string]struct{}{current: {}, orphan: {}, foreign: {}}
	f.mu.Unlock()

	cfg := orphanTestConfig(t, "sk-current")
	m := NewManager(NewHostBridge(f.call))
	m.reportOrphanedAuthRecords(context.Background(), cfg)

	var digests []string
	for _, c := range f.recorded() {
		if c.method != "host.log" {
			continue
		}
		var req hostLogReq
		if json.Unmarshal(c.payload, &req) != nil {
			continue
		}
		if !strings.Contains(req.Message, "orphaned ollama auth files") {
			continue
		}
		if got, ok := req.Fields["digests"].(string); ok {
			digests = strings.Split(got, ", ")
		}
	}
	if len(digests) != 1 {
		t.Fatalf("orphan digests reported = %v, want exactly [%s]", digests, strings.TrimSuffix(orphan, ".json"))
	}
	if want := authKeyHash("sk-removed"); digests[0] != want {
		t.Fatalf("digest = %q, want %q (digest-only, FR-011; config-sourced file must never be reported)", digests[0], want)
	}
}

// TestReportOrphanedAuthRecordsSilentWhenClean pins fail-silent: with every
// materialized file backed by config, no host.log record is emitted.
func TestReportOrphanedAuthRecordsSilentWhenClean(t *testing.T) {
	current := authFileNameFromHash(authKeyHash("sk-current"))
	f := &fakeCaller{}
	f.mu.Lock()
	f.authFiles = map[string]struct{}{current: {}}
	f.mu.Unlock()

	cfg := orphanTestConfig(t, "sk-current")
	m := NewManager(NewHostBridge(f.call))
	m.reportOrphanedAuthRecords(context.Background(), cfg)

	for _, c := range f.recorded() {
		if c.method != "host.log" {
			continue
		}
		var req hostLogReq
		if json.Unmarshal(c.payload, &req) != nil {
			continue
		}
		if strings.Contains(req.Message, "orphaned ollama auth files") {
			t.Fatalf("unexpected orphan report for clean state: %s", req.Message)
		}
	}
}
