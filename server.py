"""Local-first backend for Sun Chat. Binds to loopback and never runs shell commands."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import shlex
import socket
import urllib.error
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"
SKILLS = ROOT / "skills"
MAX_BODY = 1_000_000
MAX_FILE = 500_000


def load_env_file():
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()
WORKSPACE.mkdir(exist_ok=True)
SKILLS.mkdir(exist_ok=True)

PROVIDERS = [
    {"id":"openai","name":"OpenAI","adapter":"openai","base":"https://api.openai.com/v1","key":"OPENAI_API_KEY","models":["gpt-4o-mini","gpt-4.1-mini","gpt-4o"]},
    {"id":"anthropic","name":"Anthropic","adapter":"anthropic","base":"https://api.anthropic.com/v1","key":"ANTHROPIC_API_KEY","models":["claude-3-5-haiku-latest","claude-3-7-sonnet-latest","claude-sonnet-4-20250514"]},
    {"id":"google","name":"Google Gemini","adapter":"gemini","base":"https://generativelanguage.googleapis.com/v1beta","key":"GOOGLE_API_KEY","models":["gemini-2.0-flash","gemini-2.5-flash","gemini-2.5-pro"]},
    {"id":"openrouter","name":"OpenRouter","adapter":"openai","base":"https://openrouter.ai/api/v1","key":"OPENROUTER_API_KEY","models":["openai/gpt-4o-mini","anthropic/claude-3.5-sonnet","google/gemini-2.5-flash"]},
    {"id":"nvidia","name":"NVIDIA NIM","adapter":"openai","base":"https://integrate.api.nvidia.com/v1","key":"NVIDIA_API_KEY","models":["meta/llama-3.1-70b-instruct","nvidia/llama-3.1-nemotron-70b-instruct","mistralai/mixtral-8x22b-instruct-v0.1"]},
    {"id":"groq","name":"Groq","adapter":"openai","base":"https://api.groq.com/openai/v1","key":"GROQ_API_KEY","models":["llama-3.3-70b-versatile","openai/gpt-oss-20b","qwen/qwen3-32b"]},
    {"id":"mistral","name":"Mistral","adapter":"openai","base":"https://api.mistral.ai/v1","key":"MISTRAL_API_KEY","models":["mistral-small-latest","mistral-medium-latest","mistral-large-latest"]},
    {"id":"deepseek","name":"DeepSeek","adapter":"openai","base":"https://api.deepseek.com/v1","key":"DEEPSEEK_API_KEY","models":["deepseek-chat","deepseek-reasoner"]},
    {"id":"xai","name":"xAI","adapter":"openai","base":"https://api.x.ai/v1","key":"XAI_API_KEY","models":["grok-2-latest","grok-2-mini"]},
    {"id":"cohere","name":"Cohere","adapter":"cohere","base":"https://api.cohere.com/v2","key":"COHERE_API_KEY","models":["command-r-plus","command-r"]},
    {"id":"together","name":"Together AI","adapter":"openai","base":"https://api.together.xyz/v1","key":"TOGETHER_API_KEY","models":["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo","Qwen/Qwen2.5-72B-Instruct-Turbo"]},
    {"id":"fireworks","name":"Fireworks AI","adapter":"openai","base":"https://api.fireworks.ai/inference/v1","key":"FIREWORKS_API_KEY","models":["accounts/fireworks/models/llama-v3p1-70b-instruct","accounts/fireworks/models/qwen2p5-72b-instruct"]},
]
PROVIDER_BY_ID = {item["id"]: item for item in PROVIDERS}

AGENTS = {
    "assistant": ("Assistant", "Be helpful, clear, and honest. Ask concise follow-up questions when needed."),
    "researcher": ("Researcher", "Think carefully, distinguish facts from assumptions, and organize evidence. Do not claim to have browsed the web."),
    "coder": ("Coder", "Help with software engineering. Explain assumptions, prefer secure minimal changes, and never claim unrun tests passed."),
    "writer": ("Writer", "Write naturally and clearly. Match the user's requested tone and format."),
    "critic": ("Critic", "Offer constructive counterpoints, identify risks, and suggest practical improvements without being dismissive."),
}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def provider_request(provider, model, messages, system):
    api_key = os.environ.get(provider["key"], "").strip()
    if not api_key:
        raise ApiError(400, "Add " + provider["key"] + " to your local .env file, then restart Sun Chat.")
    adapter = provider["adapter"]
    headers = {"Content-Type":"application/json", "Accept":"application/json"}
    if adapter == "anthropic":
        url = provider["base"] + "/messages"
        headers.update({"x-api-key":api_key,"anthropic-version":"2023-06-01"})
        payload = {"model":model,"max_tokens":1200,"system":system,"messages":messages}
    elif adapter == "gemini":
        url = provider["base"] + "/models/" + urllib.parse.quote(model, safe="-._") + ":generateContent?key=" + urllib.parse.quote(api_key)
        contents = [{"role":"model" if m["role"] == "assistant" else "user","parts":[{"text":m["content"]}]} for m in messages]
        headers = {"Content-Type":"application/json"}
        payload = {"systemInstruction":{"parts":[{"text":system}]},"contents":contents,"generationConfig":{"maxOutputTokens":1200}}
    elif adapter == "cohere":
        url = provider["base"] + "/chat"
        headers["Authorization"] = "Bearer " + api_key
        payload = {"model":model,"max_tokens":1200,"preamble":system,"messages":[{"role":"assistant" if m["role"] == "assistant" else "user","content":m["content"]} for m in messages]}
    else:
        url = provider["base"] + "/chat/completions"
        headers["Authorization"] = "Bearer " + api_key
        if provider["id"] == "openrouter":
            headers["HTTP-Referer"] = "http://127.0.0.1:8000"
            headers["X-Title"] = "Sun Chat"
        payload = {"model":model,"messages":[{"role":"system","content":system}]+messages,"temperature":0.7,"max_tokens":1200,"stream":False}
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read(2_000_000).decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read(2048).decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", {}).get("message", detail)
        except (ValueError, AttributeError):
            pass
        raise ApiError(502, provider["name"] + " returned HTTP " + str(error.code) + ": " + str(detail)[:400]) from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise ApiError(502, "Could not reach " + provider["name"] + ": " + str(error.reason if isinstance(error, urllib.error.URLError) else error)) from None
    except (UnicodeDecodeError, ValueError, OSError):
        raise ApiError(502, "The provider returned an unreadable response.") from None
    try:
        if adapter == "anthropic":
            return "\n".join(block.get("text", "") for block in result["content"] if block.get("type") == "text").strip()
        if adapter == "gemini":
            return "".join(part.get("text", "") for part in result["candidates"][0]["content"]["parts"]).strip()
        if adapter == "cohere":
            return "\n".join(block.get("text", "") for block in result["message"]["content"] if block.get("type") == "text").strip()
        return result["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ApiError(502, "The provider response did not contain a text reply.") from None


def safe_workspace_path(relative):
    if not isinstance(relative, str) or "\x00" in relative:
        raise ApiError(400, "Enter a valid workspace path.")
    path = (WORKSPACE / relative).resolve()
    try:
        path.relative_to(WORKSPACE.resolve())
    except ValueError:
        raise ApiError(400, "That path is outside the workspace.") from None
    return path


def list_files():
    files = []
    for path in WORKSPACE.rglob("*"):
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(WORKSPACE).parts):
            files.append({"path":path.relative_to(WORKSPACE).as_posix(),"size":path.stat().st_size})
            if len(files) >= 300:
                break
    return sorted(files, key=lambda item:item["path"].lower())


def read_mcp_config():
    path = ROOT / "mcp_servers.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        servers = data.get("servers", [])
        return [s for s in servers if isinstance(s, dict) and isinstance(s.get("name"), str) and isinstance(s.get("url"), str)]
    except (OSError, ValueError, AttributeError):
        raise ApiError(500, "mcp_servers.json is invalid JSON.") from None


def mcp_server(name):
    server = next((s for s in read_mcp_config() if s["name"] == name), None)
    if not server:
        raise ApiError(404, "MCP server is not configured.")
    parsed = urllib.parse.urlparse(server["url"])
    allowed = {host.strip().lower() for host in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if host.strip()}
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or parsed.username or parsed.password or host not in allowed:
        raise ApiError(403, "MCP server must use HTTPS and its hostname must be listed in MCP_ALLOWED_HOSTS in .env.")
    try:
        addresses = {entry[4][0] for entry in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
        if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
            raise ApiError(403, "MCP server host must resolve only to public IP addresses.")
    except socket.gaierror:
        raise ApiError(502, "Could not resolve the configured MCP server host.") from None
    return server


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def mcp_post(server, payload, session_id=None):
    headers = {"Content-Type":"application/json","Accept":"application/json, text/event-stream"}
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    request = urllib.request.Request(server["url"], data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=30) as response:
            body = response.read(1_000_000).decode("utf-8", "replace")
            session_id = response.headers.get("Mcp-Session-Id", session_id)
            if not body.strip():
                return None, session_id
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                body = next((line[5:].strip() for line in body.splitlines() if line.startswith("data:")), "{}")
            return json.loads(body), session_id
    except urllib.error.HTTPError as error:
        raise ApiError(502, "MCP server returned HTTP " + str(error.code) + ".") from None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        raise ApiError(502, "Could not complete the MCP request.") from None


def mcp_tools(server):
    initialized, session = mcp_post(server, {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"Sun Chat","version":"1.0"}}})
    if initialized and initialized.get("error"):
        raise ApiError(502, "MCP initialization failed.")
    mcp_post(server, {"jsonrpc":"2.0","method":"notifications/initialized"}, session)
    result, session = mcp_post(server, {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}, session)
    if not result or result.get("error"):
        raise ApiError(502, "MCP server did not return a tool list.")
    return result.get("result", {}).get("tools", []), session


def mcp_call(server, tool_name, arguments):
    tools, session = mcp_tools(server)
    tool = next((item for item in tools if item.get("name") == tool_name), None)
    if not tool:
        raise ApiError(404, "That tool is not exposed by this MCP server.")
    result, _ = mcp_post(server, {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":tool_name,"arguments":arguments}}, session)
    if not result or result.get("error"):
        raise ApiError(502, "MCP tool call failed.")
    return result.get("result", {})


class Handler(SimpleHTTPRequestHandler):
    server_version = "SunChat"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def send_json(self, status, data):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def body_json(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ApiError(400, "Invalid Content-Length.") from None
        if size < 0 or size > MAX_BODY:
            raise ApiError(413, "Request body is too large.")
        try:
            return json.loads(self.rfile.read(size).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "Request body must be valid JSON.") from None

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            return self.send_json(200, {"ok":True,"service":"Sun Chat","local_only":True})
        if parsed.path == "/api/providers":
            return self.send_json(200, [{"id":p["id"],"name":p["name"],"models":p["models"],"configured":bool(os.environ.get(p["key"]))} for p in PROVIDERS])
        if parsed.path == "/api/agents":
            return self.send_json(200, [{"id":key,"name":value[0],"instructions":value[1]} for key,value in AGENTS.items()])
        if parsed.path == "/api/skills":
            skills = [{"id":p.stem,"name":p.stem.replace("-"," ").title(),"content":p.read_text(encoding="utf-8")[:12000]} for p in SKILLS.glob("*.md")]
            return self.send_json(200, skills)
        if parsed.path == "/api/files":
            params = urllib.parse.parse_qs(parsed.query)
            relative = params.get("path", [""])[0]
            if not relative:
                return self.send_json(200, {"files":list_files()})
            path = safe_workspace_path(relative)
            if not path.is_file():
                return self.send_json(404, {"error":"File not found in workspace."})
            if path.stat().st_size > MAX_FILE:
                return self.send_json(413, {"error":"File exceeds the 500 KB editor limit."})
            try:
                return self.send_json(200, {"path":path.relative_to(WORKSPACE).as_posix(),"content":path.read_text(encoding="utf-8")})
            except UnicodeDecodeError:
                return self.send_json(415, {"error":"Only UTF-8 text files can be opened in the editor."})
        if parsed.path == "/api/mcp/servers":
            servers = [{"name":s["name"],"url":s["url"]} for s in read_mcp_config()]
            return self.send_json(200, {"servers":servers,"allowed_hosts":[h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS","").split(",") if h.strip()]})
        if parsed.path == "/api/mcp/tools":
            name = urllib.parse.parse_qs(parsed.query).get("server", [""])[0]
            tools, _ = mcp_tools(mcp_server(name))
            return self.send_json(200, {"tools":[{"name":t.get("name"),"description":t.get("description","")[:500],"inputSchema":t.get("inputSchema",{})} for t in tools]})
        return super().do_GET()

    def do_POST(self):
        try:
            data = self.body_json()
            if not isinstance(data, dict):
                raise ApiError(400, "Request body must be a JSON object.")
            if self.path == "/api/chat":
                return self.chat(data)
            if self.path == "/api/files":
                return self.write_file(data)
            if self.path == "/api/terminal":
                return self.terminal(data)
            if self.path == "/api/mcp/servers":
                return self.add_mcp_server(data)
            if self.path == "/api/mcp/call":
                name, tool = data.get("server"), data.get("tool")
                arguments = data.get("arguments", {})
                if not isinstance(name, str) or not isinstance(tool, str) or not isinstance(arguments, dict):
                    raise ApiError(400, "Choose an MCP server and tool, with a JSON object of arguments.")
                return self.send_json(200, {"result":mcp_call(mcp_server(name), tool, arguments)})
            raise ApiError(404, "API route not found.")
        except ApiError as error:
            return self.send_json(error.status, {"error":str(error)})
        except (BrokenPipeError, ConnectionResetError):
            return

    def chat(self, data):
        provider = PROVIDER_BY_ID.get(data.get("provider"))
        if not provider:
            raise ApiError(400, "Choose a supported provider.")
        model = data.get("model")
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", model):
            raise ApiError(400, "Enter a valid model ID.")
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) > 40:
            raise ApiError(400, "Send between 1 and 40 conversation messages.")
        clean_messages = []
        for item in messages:
            if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") or not isinstance(item.get("content"), str) or len(item["content"]) > 20000:
                raise ApiError(400, "Conversation contains an invalid or oversized message.")
            clean_messages.append({"role":item["role"],"content":item["content"]})
        if clean_messages[-1]["role"] != "user":
            raise ApiError(400, "The last conversation message must be from the user.")
        agents = data.get("agents", [])
        if not isinstance(agents, list) or not agents or len(agents) > 5:
            raise ApiError(400, "Choose between 1 and 5 agents for a reply.")
        skill_id = data.get("skill")
        skill_text = ""
        if skill_id:
            if not isinstance(skill_id, str) or not re.fullmatch(r"[a-z0-9-]{1,48}", skill_id):
                raise ApiError(400, "Invalid skill selection.")
            skill_path = (SKILLS / (skill_id + ".md")).resolve()
            if skill_path.parent != SKILLS.resolve() or not skill_path.is_file():
                raise ApiError(404, "Selected skill was not found.")
            skill_text = "\n\nSkill instructions:\n" + skill_path.read_text(encoding="utf-8")[:12000]
        replies = []
        for agent in agents:
            if not isinstance(agent, dict):
                raise ApiError(400, "Agent details must be objects.")
            name = str(agent.get("name", "Assistant"))[:48]
            instructions = str(agent.get("instructions", ""))[:4000]
            system = ("You are " + name + ". " + instructions + skill_text).strip()
            replies.append({"name":name,"text":provider_request(provider, model, clean_messages, system)})
        return self.send_json(200, {"replies":replies})

    def write_file(self, data):
        relative, content = data.get("path"), data.get("content")
        if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_FILE:
            raise ApiError(413, "Save a UTF-8 text file smaller than 500 KB.")
        path = safe_workspace_path(relative)
        if path == WORKSPACE.resolve() or not path.name:
            raise ApiError(400, "Choose a file path inside the workspace.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return self.send_json(200, {"ok":True,"path":path.relative_to(WORKSPACE).as_posix()})

    def terminal(self, data):
        command = data.get("command")
        if not isinstance(command, str) or len(command) > 1000:
            raise ApiError(400, "Enter a command under 1000 characters.")
        try:
            args = shlex.split(command)
        except ValueError:
            raise ApiError(400, "Check the command's quotes and try again.") from None
        if not args:
            return self.send_json(200, {"output":""})
        op, rest = args[0], args[1:]
        if op == "help":
            output = "Safe workspace commands: pwd, ls [path], cat <file>, find <name>. Use the Files panel to create or edit files. No system shell or arbitrary command execution is available."
        elif op == "pwd" and not rest:
            output = "/workspace"
        elif op == "ls" and len(rest) <= 1:
            directory = safe_workspace_path(rest[0] if rest else "")
            if not directory.is_dir():
                raise ApiError(400, "That workspace path is not a directory.")
            output = "\n".join(sorted(item.name + ("/" if item.is_dir() else "") for item in directory.iterdir() if not item.name.startswith("."))) or "(empty)"
        elif op == "cat" and len(rest) == 1:
            path = safe_workspace_path(rest[0])
            if not path.is_file() or path.stat().st_size > MAX_FILE:
                raise ApiError(404, "File not found or exceeds the editor limit.")
            try:
                output = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise ApiError(415, "Only UTF-8 text files can be read.") from None
        elif op == "find" and len(rest) == 1:
            output = "\n".join(item["path"] for item in list_files() if rest[0].lower() in item["path"].lower()) or "No matching files."
        else:
            raise ApiError(400, "Command not allowed. Run 'help' to see safe workspace commands.")
        return self.send_json(200, {"output":output[:12000]})

    def add_mcp_server(self, data):
        name, url = data.get("name"), data.get("url")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9 _.-]{1,48}", name.strip()):
            raise ApiError(400, "Use a short name with letters, numbers, spaces, dots, dashes, or underscores.")
        parsed = urllib.parse.urlparse(url if isinstance(url, str) else "")
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ApiError(400, "MCP servers must use an HTTPS URL without embedded credentials.")
        servers = read_mcp_config()
        if any(s["name"].lower() == name.strip().lower() for s in servers):
            raise ApiError(409, "An MCP server with that name already exists.")
        if len(servers) >= 10:
            raise ApiError(400, "A maximum of 10 MCP servers can be configured.")
        servers.append({"name":name.strip(),"url":url})
        (ROOT / "mcp_servers.json").write_text(json.dumps({"servers":servers}, indent=2), encoding="utf-8")
        return self.send_json(201, {"ok":True,"server":{"name":name.strip(),"url":url},"note":"Add the hostname to MCP_ALLOWED_HOSTS in .env, restart, then inspect tools before calling them."})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Sun Chat is available at http://127.0.0.1:8000")
    print("Bound to loopback only. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Sun Chat.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
