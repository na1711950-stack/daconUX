const TERMINAL_TITLE = "Dacon Q&A Desk Autostart";
const ENSURE_CMD = "powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ensure_server.ps1";

function isDaconWorkspace(ws) {
  const norm = String(ws?.path || "").replace(/\\/g, "/").toLowerCase();
  return norm.endsWith("/dacon") || String(ws?.name || "").toLowerCase() === "dacon";
}

async function ensureRunning(orca, notifyOnStart = false) {
  await orca.host.call("statusBar.update", {
    id: "dacon-desk-status",
    text: "Dacon :8000 starting…",
    tone: "warning",
  });

  const { workspaces } = await orca.host.call("workspace.list");
  const target = (workspaces || []).find(isDaconWorkspace);
  if (!target) {
    await orca.host.call("statusBar.update", {
      id: "dacon-desk-status",
      text: "Dacon (no workspace)",
      tone: "danger",
      tooltip: "Open C:\\Users\\lynn3\\Desktop\\dacon workspace to autostart.",
    });
    return;
  }

  const { terminals } = await orca.host.call("terminal.list", { workspaceId: target.id });
  const existing = (terminals || []).find((t) => t.title === TERMINAL_TITLE);
  let termId = existing?.id;
  if (termId) {
    await orca.host.call("terminal.sendText", { terminalId: termId, text: ENSURE_CMD, enter: true });
  } else {
    const created = await orca.host.call("terminal.create", {
      workspaceId: target.id,
      title: TERMINAL_TITLE,
      command: ENSURE_CMD,
    });
    termId = created.terminalId;
  }

  let tunnelUrl = "";
  let serverUp = false;
  for (let i = 0; i < 12; i += 1) {
    await new Promise((r) => setTimeout(r, 1000));
    try {
      const out = await orca.host.call("terminal.read", { terminalId: termId, maxLines: 40 });
      const text = (out.lines || []).join("\n");
      if (text.includes("SERVER=UP")) serverUp = true;
      const m = text.match(/TUNNEL_URL=(https:\/\/\S+)/);
      if (m) tunnelUrl = m[1];
      if (serverUp && tunnelUrl) break;
    } catch {
      // keep waiting briefly
    }
  }

  await orca.host.call("statusBar.update", {
    id: "dacon-desk-status",
    text: serverUp ? "Dacon :8000 ON" : "Dacon :8000 check",
    tone: serverUp ? "success" : "warning",
    tooltip: tunnelUrl
      ? `Local: http://127.0.0.1:8000 | Tunnel: ${tunnelUrl}`
      : "Local: http://127.0.0.1:8000/?mode=host&tab=triage&comp=dacon:236771&qid=418545",
  });

  if (notifyOnStart && serverUp) {
    await orca.host.call("notifications.show", {
      title: "Dacon Q&A Desk 실행됨",
      body: tunnelUrl || "http://127.0.0.1:8000/",
    });
  }
}

export default async function activate(orca) {
  orca.commands.register("dacon-desk.ensure", async () => {
    await ensureRunning(orca, true);
  });
  ensureRunning(orca, false).catch((err) => {
    orca.log(`autostart failed: ${String(err)}`);
  });
}
