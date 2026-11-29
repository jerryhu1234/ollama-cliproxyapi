package chatcompletions

import (
	"encoding/json"
	"strings"
	"testing"

	"ollama-cliproxyapi/internal/errclass"
)

// The terminal tool-args guard fires when the UPSTREAM finished the stream
// with unparseable function-call arguments (model degeneration or a length
// cut mid-arguments). That is an upstream fault: the host's own apply_patch
// stream failures return 502 retryable (helps.ApplyPatchUpstreamErrorMessage
// precedent), so the guard must classify ClassUpstream/502/retryable, never
// translation 400 (a request-fault verdict would blame the client and skip
// the host's recoverable-failure branch). Both terminal sites — the [DONE]
// validateAccumulatedTools guard (which reads the passthrough-observed
// heldFinish) and the conversion-path finish guard — carry the upstream
// finish_reason attribution.

// toolFrame renders one upstream Chat Completions data: line carrying an
// optional tool_calls delta for index 0 (id/name/arguments), an optional
// finish_reason, and an optional usage trailer. json.Marshal owns every
// escape; no hand-written JSON here.
func toolFrame(t *testing.T, id, name, args, finish string, usage bool) string {
	t.Helper()
	delta := map[string]any{}
	if name != "" || (id != "" && args != "") || args != "" {
		tc := map[string]any{"index": 0}
		if id != "" {
			tc["id"] = id
		}
		if name != "" {
			tc["type"] = "function"
		}
		tc["function"] = map[string]any{"name": name, "arguments": args}
		delta["tool_calls"] = []any{tc}
	}
	choice := map[string]any{"index": 0, "delta": delta}
	if finish != "" {
		// finish_reason lives at the choice level on the real wire
		// (ccChunkChoice.FinishReason), never inside delta.
		choice["finish_reason"] = finish
	}
	if usage {
		choice["usage"] = map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
	}
	raw, err := json.Marshal(map[string]any{"id": "c1", "model": "m", "choices": []any{choice}})
	if err != nil {
		t.Fatalf("marshal chunk: %v", err)
	}
	return "data: " + string(raw) + "\n\n"
}

// brokenToolFrames: fragment one opens the JSON object ({"path), fragment
// two arrives bound to a DIFFERENT call id on the same index and its text
// never closes the object — the concatenation stays invalid while the
// upstream still terminates cleanly with finish_reason and [DONE].
func brokenToolFrames(t *testing.T) []string {
	t.Helper()
	return []string{
		toolFrame(t, "call_1", "fs_write", "{\"path", "", false),
		toolFrame(t, "call_2", "", ":/tmp/x}", "", false),
		toolFrame(t, "", "", "", "tool_calls", false),
		toolFrame(t, "", "", "", "tool_calls", true),
		"data: [DONE]\n\n",
	}
}

func feedFramesFor(t *testing.T, sourceFormat string, frames []string) (done bool, eErr *errclass.Error) {
	t.Helper()
	sc := NewStreamConverter(sourceFormat)
	for i, frame := range frames {
		events, d, e := sc.Feed([]byte(frame))
		_ = events
		if e != nil {
			return d, e
		}
		if d {
			if i != len(frames)-1 {
				t.Fatalf("stream done early at frame %d/%d", i, len(frames))
			}
			return true, nil
		}
	}
	return false, nil
}

// The terminal tool-args guard fires when the UPSTREAM finished the stream
// with unparseable function-call arguments (model degeneration or a length
// cut mid-arguments). That is an upstream fault: the host's own apply_patch
// stream failures return 502 retryable, so the guard must classify
// ClassUpstream/502/retryable, never translation 400.
func TestToolArgsGuardClassifiesUpstreamFault(t *testing.T) {
	done, eErr := feedFramesFor(t, "openai", brokenToolFrames(t))
	if eErr == nil {
		t.Fatalf("guard did not fire")
	}
	if eErr.Class != errclass.ClassUpstream {
		t.Fatalf("class = %v, want %v", eErr.Class, errclass.ClassUpstream)
	}
	if eErr.StatusCode != 502 || !eErr.Retryable {
		t.Fatalf("status = %d retryable = %t, want 502 retryable", eErr.StatusCode, eErr.Retryable)
	}
	if !strings.Contains(eErr.Message, "tool call arguments were incomplete") {
		t.Fatalf("message = %q, want the guard wording", eErr.Message)
	}
	if !strings.Contains(eErr.Message, `"tool_calls"`) {
		t.Fatalf("message = %q, want the upstream finish reason", eErr.Message)
	}
	if done {
		t.Fatalf("done = true alongside guard failure")
	}
}

// The same verdict is required on the conversion path, whose guard fires at
// the finish_reason frame itself and attributes choice.FinishReason.
func TestToolArgsGuardClassifiesUpstreamFaultConversionPath(t *testing.T) {
	done, eErr := feedFramesFor(t, "openai-response", brokenToolFrames(t))
	if eErr == nil {
		t.Fatalf("guard did not fire")
	}
	if eErr.Class != errclass.ClassUpstream {
		t.Fatalf("class = %v, want %v", eErr.Class, errclass.ClassUpstream)
	}
	if eErr.StatusCode != 502 || !eErr.Retryable {
		t.Fatalf("status = %d retryable = %t, want 502 retryable", eErr.StatusCode, eErr.Retryable)
	}
	if !strings.Contains(eErr.Message, `"tool_calls"`) {
		t.Fatalf("message = %q, want the upstream finish reason", eErr.Message)
	}
	if done {
		t.Fatalf("done = true alongside guard failure")
	}
}
