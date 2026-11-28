# ============================================================
# Integracao com GitHub Actions: dispara o workflow e mostra o status da ultima execucao.
# Token e repositorio ficam em st.secrets (nunca no codigo).
# ============================================================
from __future__ import annotations

import requests

API = "https://api.github.com"


def get_cfg(secrets) -> dict | None:
    """Le [github] dos secrets. Retorna None se nao estiver configurado."""
    try:
        g = secrets["github"]
        cfg = dict(token=str(g["token"]).strip(), repo=str(g["repo"]).strip(),
                   workflow=str(g.get("workflow", "test.yml")).strip(),
                   ref=str(g.get("ref", "main")).strip())
        return cfg if cfg["token"] and "/" in cfg["repo"] else None
    except Exception:
        return None


def _headers(cfg):
    return {"Authorization": f"Bearer {cfg['token']}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def _erro(r) -> str:
    try:
        detalhe = r.json().get("message", "")
    except Exception:
        detalhe = r.text[:200]
    dicas = {401: "token inválido ou expirado", 403: "token sem permissão 'Actions: Read and write' neste repositório",
             404: "repositório ou workflow não encontrado (confira repo e nome do arquivo .yml)",
             422: "o workflow não tem 'workflow_dispatch' ou a branch (ref) não existe"}
    return f"HTTP {r.status_code}: {dicas.get(r.status_code, detalhe)}"


def dispatch(cfg: dict) -> tuple[bool, str]:
    url = f"{API}/repos/{cfg['repo']}/actions/workflows/{cfg['workflow']}/dispatches"
    try:
        r = requests.post(url, headers=_headers(cfg), json={"ref": cfg["ref"]}, timeout=15)
    except requests.RequestException as ex:
        return False, f"Falha de rede: {ex}"
    if r.status_code == 204:
        return True, "Workflow disparado. Aguarde alguns segundos e atualize o status."
    return False, _erro(r)


def latest_run(cfg: dict) -> tuple[dict | None, str | None]:
    url = f"{API}/repos/{cfg['repo']}/actions/workflows/{cfg['workflow']}/runs"
    try:
        r = requests.get(url, headers=_headers(cfg), params={"per_page": 1}, timeout=15)
    except requests.RequestException as ex:
        return None, f"Falha de rede: {ex}"
    if r.status_code != 200:
        return None, _erro(r)
    runs = r.json().get("workflow_runs", [])
    if not runs:
        return None, None
    x = runs[0]
    return dict(status=x.get("status"), conclusion=x.get("conclusion"), url=x.get("html_url"),
                criado=x.get("created_at"), evento=x.get("event"), numero=x.get("run_number")), None


def estado_legivel(run: dict) -> str:
    if run["status"] != "completed":
        return {"queued": "⏳ na fila", "in_progress": "🔄 em execução"}.get(run["status"], run["status"])
    return {"success": "✅ sucesso", "failure": "❌ falhou", "cancelled": "⚪ cancelado"}.get(
        run["conclusion"], str(run["conclusion"]))
