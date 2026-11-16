package plugin

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// authSyncLocks serializes syncAccountEmail per auth-file path. Entries are
// never removed — the set of materialized auth files is small and stable.
var authSyncLocks sync.Map // path -> *sync.Mutex

func lockAuthSyncPath(path string) func() {
	muAny, _ := authSyncLocks.LoadOrStore(path, &sync.Mutex{})
	mu := muAny.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

// syncAccountEmail persists one account's email into its own auth file so the
// host can surface it as the credential's email (and the management panel can
// title the entry with the mailbox instead of the key hash).
//
// The write goes straight to the existing file rather than through
// host.auth.save. ParseAuth deliberately leaves file-backed AuthData.ID empty,
// so the auth-directory watcher and host.auth.save both canonicalize identity
// from the same auth-dir-relative path (including .json). Atomic replacement
// therefore updates that one logical credential; it does not create a second
// physical auth file or add an email-based identity discriminator.
//
// The email is the only field that changes: the existing bytes are edited in
// place, so api_key, disabled, label, id and any host-managed metadata survive
// byte for byte. Failures are reported to the caller, which treats them as
// best-effort so a quota refresh never fails over a cosmetic sync.
func (m *Manager) syncAccountEmail(ctx context.Context, key, email string) error {
	if m.bridge == nil {
		return fmt.Errorf("account email sync unavailable: no host bridge")
	}
	email = strings.TrimSpace(email)
	if email == "" {
		return fmt.Errorf("account email sync skipped: account reported no email")
	}
	id := authRecordIDFromHash(authKeyHash(key))
	fileName := authFileNameFromHash(authKeyHash(key))

	entries, err := m.bridge.AuthList(ctx)
	if err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	path := ""
	known := ""
	for _, entry := range entries {
		// The host's FileTokenStore derives entry.ID from the file path
		// ("...-key-<hash>.json"), the plugin's materializer from the bare
		// digest; compare with the suffix stripped so both spellings match,
		// keeping the file-name fallback for hosts that expose another ID.
		entryID := strings.TrimSuffix(strings.TrimSpace(entry.ID), ".json")
		if !strings.EqualFold(entryID, id) && strings.TrimSpace(entry.Name) != fileName {
			continue
		}
		path = strings.TrimSpace(entry.Path)
		known = strings.TrimSpace(entry.Email)
		break
	}
	if path == "" {
		return fmt.Errorf("account email sync skipped: no auth file for this key")
	}
	if known == email {
		return nil
	}
	if !strings.HasSuffix(path, ".json") {
		return fmt.Errorf("account email sync skipped: auth path is not a json file")
	}
	// Serialize the read-merge-rename critical section per path: overlapping
	// refresh ticks targeting the same credential must not interleave their
	// read-merge windows. An in-process mutex is the right scope — every
	// writer to this file (quota refresh ticks) lives in this process, and
	// a sidecar lock file would litter the host's watched auth dir.
	unlock := lockAuthSyncPath(path)
	defer unlock()

	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	if !gjson.ValidBytes(raw) {
		return fmt.Errorf("account email sync skipped: auth file is not valid json")
	}
	if gjson.GetBytes(raw, "email").String() == email {
		return nil
	}
	merged, err := sjson.SetBytes(raw, "email", email)
	if err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	// Atomic replace: the watcher reads the file on every write event, so a
	// partially written file would make it drop the event and never retry.
	// The temp name deliberately avoids the .json suffix the watcher filters
	// on, so only the rename is observed.
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".ollama-email-*.tmp")
	if err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	tmpPath := tmp.Name()
	defer func() { _ = os.Remove(tmpPath) }()
	if _, err := tmp.Write(merged); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("account email sync failed: %w", err)
	}
	// fsync before the rename: after a crash the watcher-reloaded file must
	// not point at zeroed/partial blocks (rename alone is only metadata).
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("account email sync failed: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("account email sync failed: %w", err)
	}
	// Persist the rename itself (best effort: failure loses durability, not
	// correctness — the next quota refresh resyncs the email).
	if dirf, derr := os.Open(dir); derr == nil {
		_ = dirf.Sync()
		_ = dirf.Close()
	}
	return nil
}

// accountEmails maps each Ollama credential id to the mailbox already stored
// on its auth file. Missing or unreadable entries are omitted so the quota
// page can treat those keys as never-refreshed and fetch them once.
// AuthList is a local host callback, not an upstream round-trip.
func (m *Manager) accountEmails(ctx context.Context) map[string]string {
	out := make(map[string]string)
	if m == nil || m.bridge == nil {
		return out
	}
	if ctx != nil && ctx.Err() != nil {
		return out
	}
	entries, err := m.bridge.AuthList(ctx)
	if err != nil {
		return out
	}
	for _, entry := range entries {
		email := strings.TrimSpace(entry.Email)
		if email == "" {
			continue
		}
		if id := strings.TrimSpace(entry.ID); id != "" {
			out[id] = email
		}
		if name := strings.TrimSpace(entry.Name); name != "" {
			out[strings.TrimSuffix(name, ".json")] = email
		}
	}
	return out
}
