import type { ChatStreamEvent } from "./types";

function parseBlock(block: string): ChatStreamEvent | null {
  const trimmed = block.trim();
  if (!trimmed.startsWith("data:")) return null;
  try {
    return JSON.parse(trimmed.slice(5).trim()) as ChatStreamEvent;
  } catch {
    return null;
  }
}

/**
 * Read the chat endpoint's Server-Sent Events stream.
 * Events that arrive in the same network read are delivered together, so the UI
 * re-renders once per read instead of once per token.
 */
export async function readChatStream(
  response: Response,
  onEvents: (events: ChatStreamEvent[]) => void,
): Promise<void> {
  if (!response.body) throw new Error("No response body received from the server.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const emit = (blocks: string[]) => {
    const events = blocks.map(parseBlock).filter((event) => event !== null);
    if (events.length) onEvents(events);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    emit(blocks);
  }

  buffer += decoder.decode();
  if (buffer) emit([buffer]);
}
