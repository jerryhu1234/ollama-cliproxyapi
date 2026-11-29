package messages

// Cache-creation TTL-object fallback pins (CommandCode 88b7628 port): the
// legacy `cache_creation_input_tokens` scalar is authoritative; the
// `cache_creation` TTL object only fills the scalar's absence, matching the
// host CPA ≥8.1.1 parser. The cc leg must not drop cache-write totals at the
// boundary.

import (
	"encoding/json"
	"testing"
)

func TestConvertMessagesCacheCreationObjectFallback(t *testing.T) {
	// Upstream may omit the legacy scalar and report only the TTL object
	// (the shape the host CPA ≥8.1.1 parses); the converter must not lose
	// cache-write tokens in that case.
	body := `{"id":"m","model":"m","content":[{"type":"text","text":"x"}],"stop_reason":"end_turn","usage":{"input_tokens":4,"output_tokens":2,"cache_read_input_tokens":3,"cache_creation":{"ephemeral_5m_input_tokens":2,"ephemeral_1h_input_tokens":3}}}`
	for _, format := range []string{"openai", "openai-response"} {
		out, eErr := ConvertNonStreamResponse(format, 200, []byte(body))
		if eErr != nil {
			t.Fatalf("%s: %v", format, eErr)
		}
		var m map[string]any
		if err := json.Unmarshal(out, &m); err != nil {
			t.Fatal(err)
		}
		u := m["usage"].(map[string]any)
		if u["prompt_tokens"] != float64(12) && u["input_tokens"] != float64(12) {
			t.Fatalf("%s input = %v", format, u)
		}
		if format == "openai-response" && u["input_tokens_details"].(map[string]any)["cache_write_tokens"] != float64(5) {
			t.Fatalf("%s responses cache write = %v", format, u)
		}
		if format == "openai" && u["prompt_tokens_details"].(map[string]any)["cache_creation_tokens"] != float64(5) {
			t.Fatalf("%s cc cache write = %v", format, u)
		}
	}
}

func TestConvertMessagesScalarCacheCreationWinsOverObject(t *testing.T) {
	// When both the legacy scalar and the TTL object are present the scalar is
	// authoritative (the object only fills the scalar's absence).
	body := `{"id":"m","model":"m","content":[{"type":"text","text":"x"}],"stop_reason":"end_turn","usage":{"input_tokens":4,"output_tokens":2,"cache_read_input_tokens":3,"cache_creation_input_tokens":7,"cache_creation":{"ephemeral_5m_input_tokens":2,"ephemeral_1h_input_tokens":3}}}`
	for _, format := range []string{"openai", "openai-response"} {
		out, eErr := ConvertNonStreamResponse(format, 200, []byte(body))
		if eErr != nil {
			t.Fatalf("%s: %v", format, eErr)
		}
		var m map[string]any
		if err := json.Unmarshal(out, &m); err != nil {
			t.Fatal(err)
		}
		u := m["usage"].(map[string]any)
		if u["prompt_tokens"] != float64(14) && u["input_tokens"] != float64(14) {
			t.Fatalf("%s input = %v", format, u)
		}
		if format == "openai-response" && u["input_tokens_details"].(map[string]any)["cache_write_tokens"] != float64(7) {
			t.Fatalf("%s responses cache write = %v", format, u)
		}
		if format == "openai" && u["prompt_tokens_details"].(map[string]any)["cache_creation_tokens"] != float64(7) {
			t.Fatalf("%s cc cache write = %v", format, u)
		}
	}
}

func TestStreamOpenAICacheCreationObjectFallback(t *testing.T) {
	// The TTL-object-only usage shape (scalar absent) must still contribute
	// cache-write tokens to the prompt total and the cc details bag.
	sc := NewStreamConverter("openai")
	events, _, eErr := feed(t, sc,
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"minimax\",\"usage\":{\"input_tokens\":538,\"cache_read_input_tokens\":0}}}\n\n",
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":410,\"output_tokens\":6,\"cache_read_input_tokens\":128,\"cache_creation\":{\"ephemeral_5m_input_tokens\":2,\"ephemeral_1h_input_tokens\":3}}}\n\n",
	)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	frames := dataFrames(t, events)
	usage := frames[len(frames)-1]["usage"].(map[string]any)
	if usage["prompt_tokens"] != float64(543) || usage["completion_tokens"] != float64(6) {
		t.Fatalf("usage = %v", usage)
	}
	details, ok := usage["prompt_tokens_details"].(map[string]any)
	if !ok || details["cached_tokens"] != float64(128) || details["cache_creation_tokens"] != float64(5) {
		t.Fatalf("prompt_tokens_details = %v", usage["prompt_tokens_details"])
	}
}

func TestStreamOpenAIScalarCacheCreationWinsOverObject(t *testing.T) {
	sc := NewStreamConverter("openai")
	events, _, eErr := feed(t, sc,
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"minimax\",\"usage\":{\"input_tokens\":538,\"cache_read_input_tokens\":0}}}\n\n",
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":410,\"output_tokens\":6,\"cache_read_input_tokens\":128,\"cache_creation_input_tokens\":7,\"cache_creation\":{\"ephemeral_5m_input_tokens\":2,\"ephemeral_1h_input_tokens\":3}}}\n\n",
	)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	frames := dataFrames(t, events)
	usage := frames[len(frames)-1]["usage"].(map[string]any)
	if usage["prompt_tokens"] != float64(545) {
		t.Fatalf("usage = %v", usage)
	}
	details, ok := usage["prompt_tokens_details"].(map[string]any)
	if !ok || details["cached_tokens"] != float64(128) || details["cache_creation_tokens"] != float64(7) {
		t.Fatalf("prompt_tokens_details = %v", usage["prompt_tokens_details"])
	}
}
