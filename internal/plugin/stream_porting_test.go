// Streaming-pipeline port tests (from the commandcode plugin repo @ ab23222):
// zero-output guard 502, prefetch pump ordering / byte accounting, and the
// batched stream_emit gate. Kept in a dedicated file so the existing
// executor/hostbridge test files stay untouched by the port.

package plugin

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

// execStreamReqBodyForKeyWithPath builds a stream request carrying the host's
// request-path metadata (v8.1.3 RequestPathMetadataKey = "request_path"). The
// path gates the batched emit optimization (batchingAllowed).
func execStreamReqBodyForKeyWithPath(model, format string, body []byte, downStreamID, key, path string) []byte {
	b, _ := json.Marshal(executorRequest{
		ExecutorRequest: pluginapi.ExecutorRequest{
			AuthProvider: ProviderID, AuthAttributes: map[string]string{"api_key": key},
			Model: model, SourceFormat: format, OriginalRequest: body, Stream: true,
			Metadata: map[string]any{"request_path": path},
		},
		StreamID:       downStreamID,
		HostCallbackID: "cb-test",
	})
	return b
}

// allCalls snapshots every captured host callback in order.
func allCalls(f *fakeCaller) []capturedCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]capturedCall, len(f.calls))
	copy(out, f.calls)
	return out
}

// lastDownstreamCloses returns the host.stream.close (downstream) calls.
func lastDownstreamCloses(f *fakeCaller) []capturedCall {
	return f.callsOf(pluginabi.MethodHostStreamClose)
}

// withOperationID answers operation_open with a concrete id so the pump's
// deferred cancelOperation carries a non-empty operation_id on host.http.cancel.
func withOperationID(next func(string, []byte) ([]byte, error)) func(string, []byte) ([]byte, error) {
	return func(method string, payload []byte) ([]byte, error) {
		if method == pluginabi.MethodHostHTTPOperationOpen {
			return hostOK(hostOperationOpenResp{OperationID: "op-port-1"}), nil
		}
		return next(method, payload)
	}
}

func newPortingedStreamManager(t *testing.T, script streamScript) (*Manager, *fakeCaller) {
	f := &fakeCaller{}
	m := NewManager(NewHostBridge(f.call))
	t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
	f.responder = wrapWithCatalog(multiRouteCatalog, withOperationID(streamResponder(script)))
	if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(testValidYAML+testRouteOverrides)); err != nil {
		t.Fatalf("register: %v", err)
	}
	return m, f
}

// callIndexOf returns the index of the LAST captured call matching method
// whose payload contains needle ("" matches any).
func lastCallIndex(f *fakeCaller, method, needle string) int {
	idx := -1
	for i, c := range allCalls(f) {
		if c.method == method && (needle == "" || strings.Contains(string(c.payload), needle)) {
			idx = i
		}
	}
	return idx
}

func streamFrame(id, content string) string {
	return `data: {"id":"` + id + `","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"` + content + `"}}]}` + "\n\n"
}

// Pin the batchingAllowed gate itself.
func TestBatchingAllowedGate(t *testing.T) {
	cases := []struct {
		format, path string
		want         bool
	}{
		{"openai", "/v1/chat/completions", true},
		{"openai", "/api/chat/completions", true},
		{"openai", "/v1beta/models/g:streamGenerateContent", false},
		{"openai", "/v1/interactions", false},
		{"openai", "", false},
		{"claude", "/v1/messages", true},
		{"claude", "/v1beta/models/g:generateContent", false},
		{"openai-response", "/v1/responses", true},
		{"openai-response", "/v1/chat/completions", false},
	}
	for _, tc := range cases {
		if got := batchingAllowed(tc.format, tc.path); got != tc.want {
			t.Errorf("batchingAllowed(%q, %q) = %t, want %t", tc.format, tc.path, got, tc.want)
		}
	}
}

// Zero-output guard (port of CPA >=8.0.72 issue #7513): a stream that ends
// with the upstream completion terminal but never produced visible output
// must fail retryably (downstream close carries the 502 detail) instead of
// closing as a clean empty success, so the host can fail over.
// Lifecycle: the close detail must ride the existing closer path and the
// deferred cancelOperation must still run AFTER the close (ordering pinned).
func TestExecuteStreamZeroOutputTerminalFailsRetryable(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-zero",
		frames: []string{
			`data: {"id":"z1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}` + "\n\n",
			`data: {"id":"z1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n",
			"data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-zero"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	downCloses := lastDownstreamCloses(f)
	if len(downCloses) == 0 {
		t.Fatalf("zero-output stream must fail the downstream stream, not close cleanly")
	}
	var has502 bool
	for _, c := range downCloses {
		if strings.Contains(string(c.payload), "zero visible output") &&
			strings.Contains(string(c.payload), `"http_status":502`) {
			has502 = true
		}
	}
	if !has502 {
		t.Fatalf("downstream close must carry the zero-output 502 detail: %v", downCloses)
	}
	// The guard fires after at most the bookkeeping events were emitted.
	if got := f.callsOf(pluginabi.MethodHostStreamEmit); len(got) > 2 {
		t.Fatalf("guard fired after output events were emitted: %d emits", len(got))
	}
	// Lifecycle ordering: upstream+downstream closes happen inside the
	// existing closer, and the deferred cancelOperation fires after them.
	cancelIdx := lastCallIndex(f, pluginabi.MethodHostHTTPCancel, `"operation_id":"op-port-1"`)
	downIdx := lastCallIndex(f, pluginabi.MethodHostStreamClose, "zero visible output")
	upIdx := lastCallIndex(f, pluginabi.MethodHostHTTPStreamClose, "")
	if cancelIdx < 0 || downIdx < 0 || upIdx < 0 {
		t.Fatalf("missing lifecycle calls: cancel=%d down=%d up=%d", cancelIdx, downIdx, upIdx)
	}
	if upIdx > downIdx || downIdx > cancelIdx {
		t.Fatalf("close/cancel ordering violated: upstream_close=%d downstream_close=%d cancel=%d", upIdx, downIdx, cancelIdx)
	}
	if got := len(f.callsOf(pluginabi.MethodHostHTTPStreamClose)); got != 1 {
		t.Fatalf("upstream closes = %d, want 1", got)
	}
}

// stream-zero-output-fail: false restores the pre-guard contract (clean close).
func TestExecuteStreamZeroOutputGuardDisabledKeepsCleanClose(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-zoff",
		frames: []string{
			`data: {"id":"z2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}` + "\n\n",
			`data: {"id":"z2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n",
			"data: [DONE]\n\n",
		},
	})
	if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(testValidYAML+"stream-zero-output-fail: false\n")); err != nil {
		t.Fatalf("re-register: %v", err)
	}
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-zoff"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	for _, c := range lastDownstreamCloses(f) {
		if strings.Contains(string(c.payload), "zero visible output") {
			t.Fatalf("guard ran despite opt-out: %q", c.payload)
		}
	}
	// The cancelOperation lifecycle is untouched either way.
	if lastCallIndex(f, pluginabi.MethodHostHTTPCancel, `"operation_id":"op-port-1"`) < 0 {
		t.Fatal("cancelOperation must still run on the opt-out path")
	}
}

// The guard must not misfire once visible output exists.
func TestExecuteStreamVisibleOutputNeverFailsGuard(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-vout",
		frames: []string{
			`data: {"id":"v1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"}}]}` + "\n\n",
			`data: {"id":"v1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n",
			"data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-vout"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	for _, c := range lastDownstreamCloses(f) {
		if strings.Contains(string(c.payload), "zero visible output") {
			t.Fatalf("guard misfired on visible output: %q", c.payload)
		}
	}
}

// Batching: one upstream read carrying two complete events on a same-format
// chat-completions path packs into ONE stream_emit RPC.
func TestExecuteStreamBatchesEventsIntoOneEmitPerRead(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-batch",
		frames: []string{
			// One read carrying TWO complete events.
			streamFrame("c8", "he") + streamFrame("c8", "ll"),
			"data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBodyForKeyWithPath("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-batch", testKey, "/v1/chat/completions"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	if len(emits) != 1 {
		t.Fatalf("emit RPCs = %d, want 1 batched per read", len(emits))
	}
	payload := wireBody(t, decodePayload(t, emits[0]), "payload")
	if got := strings.Count(string(payload), "data: {"); got != 2 {
		t.Fatalf("batched payload carries %d data frames, want 2:\n%q", got, payload)
	}
	if !strings.HasSuffix(string(payload), "\n\n") {
		t.Fatalf("batched payload must end with a blank line: %q", payload)
	}
}

// Claude-format events are synthesized as complete SSE frames; joining them
// must not change their bytes, and one converted upstream chunk must still
// be one emit RPC.
func TestExecuteStreamBatchesClaudeEventsPerRead(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-batch-claude",
		frames: []string{
			`data: {"id":"c9","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}` + "\n\n",
			`data: {"id":"c9","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}` + "\n\n",
			"data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBodyForKeyWithPath("ollama/glm-5.3", "claude", []byte(ccRequestBody), "down-batch-claude", testKey, "/v1/messages"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	// One emit per upstream read: the terminal read ([DONE]) carries the
	// deferred message_delta/message_stop batch the converter held back.
	if len(emits) != 3 {
		for i, e := range emits {
			t.Logf("emit %d: %s", i, wireBody(t, decodePayload(t, e), "payload"))
		}
		t.Fatalf("emit RPCs = %d, want 3 (one per upstream read)", len(emits))
	}
	var blob strings.Builder
	for i, e := range emits {
		payload := wireBody(t, decodePayload(t, e), "payload")
		if !strings.Contains(string(payload), "event: ") {
			t.Fatalf("emit %d lost SSE framing: %q", i, payload)
		}
		blob.Write(payload)
	}
	for _, want := range []string{"message_start", "content_block_delta", "message_stop"} {
		if !strings.Contains(blob.String(), want) {
			t.Fatalf("missing %s in batched stream:\n%s", want, blob.String())
		}
	}
}

// Cross-format clients (gemini /v1beta, interactions endpoints) make the host
// translate each downstream CHUNK with no deframer. Batching must stay OFF
// there: one bare-JSON emit per converted event, exactly like pre-batching.
func TestExecuteStreamGateSkipsBatchingOnCrossFormatPath(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-xfmt",
		frames: []string{
			streamFrame("cg", "he") + streamFrame("cg", "ll"),
			"data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBodyForKeyWithPath("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-xfmt", testKey,
			"/v1beta/models/gemini-x:streamGenerateContent"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	if len(emits) != 2 {
		t.Fatalf("emit RPCs = %d, want 2 (one bare emit per converted event)", len(emits))
	}
	for i, e := range emits {
		payload := string(wireBody(t, decodePayload(t, e), "payload"))
		if strings.HasPrefix(payload, "data: ") {
			t.Fatalf("emit %d must be per-event bare JSON (host has no deframer on this path): %q", i, payload)
		}
	}
}

// Without request-path metadata the plugin has no evidence the host will
// deframe, so it falls back to per-event emission.
func TestExecuteStreamGateFallsBackToPerEventWithoutPathMetadata(t *testing.T) {
	event := streamFrame("cn", "x")
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-nopath",
		frames:     []string{event + event + "data: [DONE]\n\n"},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-nopath"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	if len(emits) != 2 {
		t.Fatalf("emit RPCs = %d, want 2 (one bare emit per converted event)", len(emits))
	}
	for i, e := range emits {
		payload := string(wireBody(t, decodePayload(t, e), "payload"))
		if len(payload) != 0 && strings.HasPrefix(payload, "data: ") {
			t.Fatalf("emit %d must be per-event bare JSON (no frame evidence): %q", i, payload)
		}
	}
}

// One upstream read carrying events AND [DONE]: all events must emit in that
// batch before the pump's post-emit done-handling.
func TestExecuteStreamEventsAndDoneInSameReadBatch(t *testing.T) {
	m, f := newPortingedStreamManager(t, streamScript{
		upstreamID: "up-donesame",
		frames: []string{
			streamFrame("cd", "a") + streamFrame("cd", "b") + "data: [DONE]\n\n",
		},
	})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBodyForKeyWithPath("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-donesame", testKey, "/v1/chat/completions"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	if len(emits) != 1 {
		t.Fatalf("emit RPCs = %d, want 1 batched", len(emits))
	}
	payload := string(wireBody(t, decodePayload(t, emits[0]), "payload"))
	for _, want := range []string{`"content":"a"`, `"content":"b"`} {
		if !strings.Contains(payload, want) {
			t.Fatalf("batched payload missing %q:\n%q", want, payload)
		}
	}
}

// Prefetch pin: with the reader goroutine decoupled from the emitter, events
// must still arrive strictly in upstream order, every event delivered exactly
// once, and the terminal must close cleanly (one upstream close, one
// error-free downstream close).
func TestExecuteStreamPrefetchPreservesOrder(t *testing.T) {
	var frames []string
	for i := 0; i < 12; i++ {
		frames = append(frames, streamFrame("o1", "t"+strconv.Itoa(i)))
	}
	m, f := newPortingedStreamManager(t, streamScript{upstreamID: "up-order", frames: frames})
	resp, err := m.HandleCall("executor.execute_stream",
		execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-order"))
	if err != nil {
		t.Fatalf("execute_stream: %v", err)
	}
	if env := decodeEnv(t, resp); !env.OK {
		t.Fatalf("execute_stream envelope = %+v", env.Error)
	}
	m.bridge.WaitForInFlight(5 * time.Second)
	var blob strings.Builder
	emits := f.callsOf(pluginabi.MethodHostStreamEmit)
	if len(emits) != 12 {
		t.Fatalf("emit RPCs = %d, want 12 (one per converted event)", len(emits))
	}
	for _, e := range emits {
		blob.Write(wireBody(t, decodePayload(t, e), "payload"))
	}
	for i := 0; i < 12; i++ {
		needle := `"content":"t` + strconv.Itoa(i) + `"`
		if !strings.Contains(blob.String(), needle) {
			t.Fatalf("event %d missing from stream:\n%s", i, blob.String())
		}
		// Terminal delivered exactly once: no duplicated tail event.
		if got := strings.Count(blob.String(), needle); got != 1 {
			t.Fatalf("event %d emitted %d times, want 1", i, got)
		}
	}
	if got := len(f.callsOf(pluginabi.MethodHostHTTPStreamClose)); got != 1 {
		t.Fatalf("upstream closes = %d, want 1", got)
	}
	// Exactly one terminal downstream close (this script ends at EOF without
	// a finish terminal, so the close is the pump's truncated-stream close —
	// the point here is that teardown runs exactly once, not its reason).
	if got := len(lastDownstreamCloses(f)); got != 1 {
		t.Fatalf("downstream closes = %d, want 1", got)
	}
}

// Max-response-bytes accounting under the prefetch pump.
//
// Scenario 1 (no false positive): the cap equals the EXACT total byte count
// of three frames — the strict > check must never fire, and buffered bytes
// must not double-count payloads already consumed (a broken accounting would
// trip the guard mid-stream).
//
// Scenario 2 (respects buffered bytes): the three-frame total sits exactly at
// the cap and one more 1KiB frame follows; the guard must fire with the
// max-bytes close and the extra frame's content must never reach downstream.
func TestExecuteStreamMaxResponseBytesCountsBuffered(t *testing.T) {
	f1, f2, f3 := streamFrame("m1", "a"), streamFrame("m2", "b"), streamFrame("m3", "c")
	exactCap := len(f1) + len(f2) + len(f3)
	yamlCfg := testValidYAML + testRouteOverrides + "max-response-bytes: " + strconv.Itoa(exactCap) + "\n"

	// Scenario 1: exact cap → clean terminal, no max_bytes close.
	{
		f := &fakeCaller{}
		m := NewManager(NewHostBridge(f.call))
		t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
		f.responder = wrapWithCatalog(multiRouteCatalog, withOperationID(streamResponder(streamScript{
			upstreamID: "up-capsnap", frames: []string{f1, f2, f3},
		})))
		if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(yamlCfg)); err != nil {
			t.Fatalf("register: %v", err)
		}
		resp, err := m.HandleCall("executor.execute_stream",
			execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-capsnap"))
		if err != nil {
			t.Fatalf("execute_stream: %v", err)
		}
		if env := decodeEnv(t, resp); !env.OK {
			t.Fatalf("execute_stream envelope = %+v", env.Error)
		}
		m.bridge.WaitForInFlight(5 * time.Second)
		for _, c := range lastDownstreamCloses(f) {
			if strings.Contains(string(c.payload), "max-response-bytes") {
				t.Fatalf("exact cap must not trip the guard (no double counting): %q", c.payload)
			}
		}
	}

	// Scenario 2: one more frame past the cap → guard fires, buffered frame's
	// content never delivered.
	{
		f4 := streamFrame("m4", strings.Repeat("BIGNOPAYLOAD", 100))
		f := &fakeCaller{}
		m := NewManager(NewHostBridge(f.call))
		t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
		f.responder = wrapWithCatalog(multiRouteCatalog, withOperationID(streamResponder(streamScript{
			upstreamID: "up-capover", frames: []string{f1, f2, f3, f4},
		})))
		if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(yamlCfg)); err != nil {
			t.Fatalf("register: %v", err)
		}
		resp, err := m.HandleCall("executor.execute_stream",
			execStreamReqBody("ollama/glm-5.3", "openai", []byte(ccRequestBody), "down-capover"))
		if err != nil {
			t.Fatalf("execute_stream: %v", err)
		}
		if env := decodeEnv(t, resp); !env.OK {
			t.Fatalf("execute_stream envelope = %+v", env.Error)
		}
		m.bridge.WaitForInFlight(5 * time.Second)
		downCloses := lastDownstreamCloses(f)
		if len(downCloses) == 0 || !strings.Contains(string(downCloses[len(downCloses)-1].payload), "stream exceeded max-response-bytes") {
			t.Fatalf("cap overrun must close with the max-bytes error: %v", downCloses)
		}
		var blob strings.Builder
		for _, e := range f.callsOf(pluginabi.MethodHostStreamEmit) {
			blob.Write(wireBody(t, decodePayload(t, e), "payload"))
		}
		if strings.Contains(blob.String(), "BIGNOPAYLOAD") {
			t.Fatalf("frame past the exactCap must never reach downstream:\n%s", blob.String())
		}
		// Lifecycle still holds: upstream closed and cancel ran after closes.
		cancelIdx := lastCallIndex(f, pluginabi.MethodHostHTTPCancel, `"operation_id":"op-port-1"`)
		downIdx := lastCallIndex(f, pluginabi.MethodHostStreamClose, "max-response-bytes")
		upIdx := lastCallIndex(f, pluginabi.MethodHostHTTPStreamClose, "")
		if cancelIdx < 0 || downIdx < 0 || upIdx < 0 {
			t.Fatalf("missing lifecycle calls: cancel=%d down=%d up=%d", cancelIdx, downIdx, upIdx)
		}
		if upIdx > downIdx || downIdx > cancelIdx {
			t.Fatalf("close/cancel ordering violated: upstream_close=%d downstream_close=%d cancel=%d", upIdx, downIdx, cancelIdx)
		}
	}
}
