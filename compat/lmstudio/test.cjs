const test = require("node:test");
const assert = require("node:assert/strict");
const { Chat } = require("@lmstudio/sdk");
const { main } = require("./.test/index");
const realFetch = global.fetch;
const history = Chat.from([{role:"user",content:"Hello"}]);
async function run(tools = []) {
  let execute;
  await main({ withGenerator(fn) { execute = fn; } });
  const fragments = [];
  await execute({
    abortSignal: new AbortController().signal,
    getToolDefinitions: () => tools,
    fragmentGenerated(text, opts) { fragments.push([text, opts?.reasoningType]); }
  }, history);
  return fragments;
}
function mock(s) {
  global.fetch = async (url, options) => {
    assert.equal(options.redirect, "error");
    assert.ok(options.signal);
    if (url.endsWith("/models")) return Response.json({data:[{id:"control"}]});
    assert.deepEqual(JSON.parse(options.body), {
      model:"control", messages:[{role:"user", content:"Hello"}], stream:true
    });
    return new Response(new ReadableStream({ start(ctrl) {
      for (const byte of Buffer.from(s)) ctrl.enqueue(Uint8Array.of(byte));
      ctrl.close();
    }}));
  };
}
test("fragmented UTF-8 and reasoning", async () => {
  mock('data: {"choices":[{"delta":{"reasoning_content":"one"}}]}\r\n\r\ndata: {"choices":[{"delta":{"content":"🌍"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
  assert.deepEqual(await run(), [["one","reasoning"],["🌍",undefined]]);
});
test("missing finish or terminator", async () => {
  mock("data: [DONE]\n");
  await assert.rejects(run(), /interrupted/);
  mock('data: {"choices":[{"finish_reason":"stop"}]}\n');
  await assert.rejects(run(), /interrupted/);
});
test("unsupported tools", async () => {
  await assert.rejects(run([{}]), /text only/);
});
test("cancellation closes the server stream", async () => {
  const http = require("node:http");
  let closed;
  const disconnected = new Promise(resolve => { closed = resolve; });
  const server = http.createServer((req, res) => {
    if (req.url.endsWith("/models")) return res.end(JSON.stringify({data:[{id:"control"}]}));
    res.writeHead(200, {"Content-Type": "text/event-stream"});
    res.write('data: {"choices":[{"delta":{"content":"a"}}]}\n\n');
    res.on("close", closed);  // never finishes unless the client disconnects
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  global.fetch = (url, opts) => realFetch(url.replace(":8080/", ":" + port + "/"), opts);
  try {
    let execute;
    await main({ withGenerator(fn) { execute = fn; } });
    const abort = new AbortController();
    await assert.rejects(execute({
      abortSignal: abort.signal,
      getToolDefinitions: () => [],
      fragmentGenerated() { abort.abort(); },
    }, history), { name: "AbortError" });
    await disconnected;
  } finally {
    server.closeAllConnections();
    server.close();
  }
});
test("live local server", { skip: !process.env.FAIRFORTH_TEST_PORT }, async () => {
  const port = Number(process.env.FAIRFORTH_TEST_PORT);
  global.fetch = (url, opts) => realFetch(url.replace(":8080/", ":" + port + "/"), opts);
  assert.ok((await run()).some(([s]) => s.length > 0));
});
