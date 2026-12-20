# ACP

Swival speaks the [Agent Client Protocol](https://agentclientprotocol.com) on `stdio` in both directions:

- ACP server (`--acp`): editors that act as ACP clients (Zed, `agent-client-protocol.nvim`, and similar) can drive a Swival agent the same way they drive Claude Code, Gemini CLI, or Codex.
- ACP client (`--acp-agent CMD`): Swival acts as an interactive terminal client for any external ACP agent, such as Google Antigravity (`agy acp`) or another Swival instance (`swival --acp`).

## ACP Client (`--acp-agent`)

Pass `--acp-agent CMD` to launch an unmodified ACP agent in a persistent interactive session, stream its responses and tool activity into Swival's REPL, and answer tool permission prompts directly in your terminal:

```sh
swival --acp-agent "agy acp --dangerously-skip-permissions"
```

Drop `--dangerously-skip-permissions` if you want to approve tool calls interactively.

Such usage is explicitly allowed by Google, see the [Google AI Developers Forum thread on official Antigravity ACP clients](https://discuss.ai.google.dev/t/tos-clarification-is-t3-code-official-antigravity-acp-agent-permitted-under-the-antigravity-terms-of-service/192027/2).

You can also send a single initial prompt from an interactive terminal and redirect standard output to a file or pipe:

Swival requires an interactive terminal on standard input and standard error in ACP client mode so a human is always present to review permission prompts.

Pass `--model`, `--reasoning-effort`, or `--acp-mode` to choose the agent's initial model, thinking level, or mode when supported by the agent:

```sh
swival --acp-agent "agy acp --dangerously-skip-permissions" --model gemini-4-neon --reasoning-effort high --acp-mode default
```

If an explicit model, mode, or thinking level is rejected by the agent, Swival exits with an error instead of falling back to a default.

When the agent supports appended instructions (such as `agy acp`), Swival forwards `~/.config/swival/AGENTS.md` and `~/.agents/AGENTS.md` automatically.
Agents like `agy acp` read project `AGENTS.md` files themselves, so Swival doesn't send those.
`--no-instructions` only skips the two files above, not what the agent reads on its own.

### Permissions and incompatible flags

In ACP client mode, the external agent runs its own agent loop, tools, and permission policy. Swival's own access, sandbox, review, and provider flags (`--files`, `--commands`, `--yolo`, `--sandbox`, `--reviewer`, `--self-review`, `--report`, `--provider`, and similar) do not apply and are rejected if passed alongside `--acp-agent`.

### Saving an ACP profile

Store an ACP agent as a named profile in `~/.config/swival/config.toml` or `swival.toml`:

```toml
[profiles.agy]
acp_agent = "agy acp --dangerously-skip-permissions"
model = "gemini-4-neon"
reasoning_effort = "high"
acp_mode = "default"
```

Then start it with:

```sh
swival --profile agy
```

An ACP profile can only set `acp_agent`, `acp_mode`, `model`, `reasoning_effort`, `show_thinking` and `description`.
The top-level `model` and `reasoning_effort` from your config are not used, since they are meant for Swival's own LLM.

`acp_agent` and `acp_mode` only work inside a profile, and `active_profile` can't point to an ACP profile, so normal `swival` runs and editor integrations (`swival --acp`) stay unaffected.

### Interactive commands

In ACP client REPL mode, Swival handles its own session commands locally and forwards slash commands advertised by the agent.
Once the agent advertises its commands, unrecognized slash commands are rejected locally instead of being sent as plain text.

- `/model [id]`: list available models or switch the active model
- `/mode [id]`: list available modes or switch the active mode
- `/effort [level]`, `/reasoning [level]`: list or switch the thinking level when the agent exposes one
- `/config [id value]`: inspect or update session options exposed by the agent
- `/new`, `/clear`: start a fresh session (or restart the agent if it exited)
- `/copy`: copy the agent's last answer to the clipboard
- `/status`: display agent info, session ID, model, mode, and context usage
- `/help`: list local and agent commands
- `/exit`, `/quit`: close the session and exit

Press `Ctrl-C` during a turn (or at a permission prompt) to cancel the current turn without closing the session. At a permission prompt, pressing `Enter` or `n` declines that single tool request while letting the turn continue.

To capture the protocol traffic and diagnostics for debugging, add `--acp-log`:

```sh
swival --acp-agent "agy acp --dangerously-skip-permissions" --acp-log /tmp/swival-acp-client.log
```

## ACP Server (`--acp`)

The editor is the client; swival is the agent. Pass `--acp` and swival reads newline-delimited JSON-RPC 2.0 requests on stdin and writes responses and notifications on stdout. Nothing else gets written to stdout, ever, so the JSON-RPC framing stays intact.

## Quick start

Launch swival in ACP mode:

```sh
swival --acp
```

There is no question argument. The editor opens sessions and sends prompts; swival replies with text and tool-call updates as the agent loop runs.

Pipe stdout into a JSON-RPC client, or use the editor configurations below.

To capture the wire traffic and any internal diagnostics for debugging, add `--acp-log`:

```sh
swival --acp --acp-log /tmp/swival-acp.log
```

The log captures both directions of the wire traffic plus diagnostics; stdout never carries anything but JSON-RPC frames, and stray warnings go to stderr.

## Editor setup

### Zed

Add an `agent_servers` entry to `~/.config/zed/settings.json`:

```json
{
  "agent_servers": {
    "swival": {
      "type": "custom",
      "command": "swival",
      "args": ["--acp"]
    }
  }
}
```

Open the agent panel with `cmd-?`, and then use the `+` button in the top right to start a new Swival thread.

Zed spawns one swival process per agent connection and tears it down when the panel closes. Use any provider/model flags you would normally pass to swival, including `--yolo`, `--files`, `--commands`, `--mcp-config`, and `--a2a-config`.

The CLI surface is the same as one-shot mode, with a few exceptions: `--repl`, `--serve`, and a positional question are rejected because they conflict with ACP.

### Neovim (`agent-client-protocol.nvim`)

If you use the `agent-client-protocol.nvim` plugin, register swival as a server in your config:

```lua
require("agent-client-protocol").setup({
  servers = {
    swival = {
      command = "swival",
      args = { "--acp" },
    },
  },
})
```

The exact field names depend on your plugin version; consult its README. The shape is always the same: a command and a list of arguments that produce a process speaking ACP on `stdio`.

## What is currently supported

- `initialize`, with version negotiation and capability advertisement
- `authenticate` (no-op; provider credentials live in your swival config, not in ACP)
- `session/new` with a working directory, followed by an `available_commands_update` notification advertising the supported slash commands
- `session/prompt` for a single text turn, returning when the model finishes or hits the turn limit. A prompt whose text begins with a slash (`/`) or bang (`!`) runs that command, exactly as the REPL would
- `session/cancel` to interrupt a running prompt; the prompt response then carries `stopReason: "cancelled"`
- `session/update` notifications: `agent_message_chunk` for assistant text, `tool_call` and `tool_call_update` for tool activity (with kinds `read`, `edit`, `execute`, `search`, `think`, `delete`, `fetch`, `other`)

Each ACP session is backed by a swival `Session`, so all your normal swival features are active: skills, MCP servers, A2A clients, the safety policy you chose with `--files` and `--commands`, snapshots, todos, and so on. The editor sees them as tool calls and renders them however it likes.

## Troubleshooting

If the editor says "agent not responding" or hangs on initialize, run swival the same way the editor does and check stderr:

```sh
swival --acp --acp-log /tmp/swival-acp.log < /dev/null
echo "$?"
cat /tmp/swival-acp.log
```

A clean exit with no `recv` entries in the log means swival never received a request. A log with a parse error means the editor is sending something other than newline-delimited JSON-RPC. A log with a Python traceback is a swival bug; please file an issue with the log attached.

If you want to drive swival by hand to confirm the protocol works, three lines of JSON are enough:

```sh
{
  echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{}}}'
  echo '{"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":"'"$PWD"'","mcpServers":[]}}'
  echo '{"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":"REPLACE_AFTER_NEW","prompt":[{"type":"text","text":"hello"}]}}'
} | swival --acp
```

You will need to fill in the session id from the `session/new` response before sending the prompt; the easiest way is to do it in two passes or use a small script.
