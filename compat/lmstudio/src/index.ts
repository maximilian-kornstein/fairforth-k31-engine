import type { Chat, GeneratorController, PluginContext } from "@lmstudio/sdk";

export async function generate(ctl: GeneratorController, history: Chat) {
  if (ctl.getToolDefinitions().length || history.hasFiles()) {
    throw new Error("Fairforth chat supports text only. Disable tools and remove attachments.");
  }
  const messages = Array.from(history, msg => {
    const role = msg.getRole();
    if (role === "tool" || msg.getToolCallRequests().length) {
      throw new Error("Start a new chat without tool history.");
    }
    return { role, content: msg.getText() };
  });
  const url = "http://127.0.0.1:8080/v1/";
  const options = { signal: ctl.abortSignal, redirect: "error" as const };
  const models = await fetch(url + "models", options);
  if (!models.ok) throw new Error("Check the Fairforth server on port 8080.");
  const model = (await models.json()).data?.[0]?.id;
  if (!model) throw new Error("Load Fairforth before sending a message.");
  const res = await fetch(url + "chat/completions", {
    ...options, method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages, stream: true }),
  });
  if (!res.ok || !res.body) throw new Error("Fairforth chat failed (HTTP " + res.status + ").");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new Error("Fairforth reply interrupted.");
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        if (!line.trim() || line.startsWith(":")) continue;
        if (!line.startsWith("data:")) throw new Error("Unexpected server event.");
        const data = line.slice(5).trim();
        if (data === "[DONE]") {
          if (!finished) throw new Error("Fairforth reply interrupted.");
          return;
        }
        const event = JSON.parse(data);
        if (event.error) throw new Error("Fairforth generation failed.");
        const choice = event.choices?.[0];
        if (choice?.finish_reason) finished = true;
        const delta = choice?.delta;
        const reasoning = delta?.reasoning_content ?? delta?.reasoning;
        if (reasoning) ctl.fragmentGenerated(reasoning, { reasoningType: "reasoning" });
        if (delta?.content) ctl.fragmentGenerated(delta.content);
      }
    }
  } finally {
    await reader.cancel();
  }
}

export async function main(context: PluginContext) {
  context.withGenerator(generate);
}
