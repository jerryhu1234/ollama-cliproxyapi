package messages

import (
	"strings"
	"testing"

	"ollama-cliproxyapi/internal/errclass"
)

// The Messages-route twin of the terminal tool-args guard: an upstream
// Claude stream that stops with unparseable tool_use arguments is an
// upstream fault (host apply_patch precedent: 502 retryable), classified
// ClassUpstream/502/retryable — never a translation 400.
func TestMessagesToolArgsGuardClassifiesUpstreamFault(t *testing.T) {
	// Only the responses downstream accumulates bs.args (dispatchResponses);
	// the guard therefore fires on this path. The openai downstream emits
	// chat chunks without accumulating, and claude passes frames verbatim.
	sc := NewStreamConverter("openai-response")
	frames := []string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"m\",\"usage\":{\"input_tokens\":10}}}\n\n",
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_a\",\"name\":\"f\"}}\n\n",
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"a\\\":\"}}\n\n",
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":7}}\n\n",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
	}
	var eErr *errclass.Error
	for _, frame := range frames {
		_, _, e := feed(t, sc, frame)
		if e != nil {
			eErr = e
			break
		}
	}
	if eErr == nil {
		t.Fatalf("guard did not fire")
	}
	if eErr.Class != errclass.ClassUpstream {
		t.Fatalf("class = %v, want %v", eErr.Class, errclass.ClassUpstream)
	}
	if eErr.StatusCode != 502 || !eErr.Retryable {
		t.Fatalf("status = %d retryable = %t, want 502 retryable", eErr.StatusCode, eErr.Retryable)
	}
	if !strings.Contains(eErr.Message, "tool arguments were incomplete") {
		t.Fatalf("message = %q, want the guard wording", eErr.Message)
	}
	if !strings.Contains(eErr.Message, `"max_tokens"`) {
		t.Fatalf("message = %q, want the upstream stop reason", eErr.Message)
	}
}
