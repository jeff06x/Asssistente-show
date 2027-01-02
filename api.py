from datetime import date, datetime, timedelta
import json
import math
import os
import shutil
import uuid
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="MeuRoadie API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("temp", exist_ok=True)
os.makedirs("shows", exist_ok=True)

GROQ_API_KEY  = os.environ.get("GROQ_API_KEY", "")
GROQ_URL      = "https://api.groq.com/openai/v1/chat/completions"
GROQ_WHISPER  = "https://api.groq.com/openai/v1/audio/transcriptions"
SUPABASE_URL  = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY  = os.environ.get("SUPABASE_KEY", "")

# ---------------------------------------------------------------------------
# Helpers Supabase
# ---------------------------------------------------------------------------

def _sb_ok() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)

def _sb_hdr() -> dict:
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

def _sb_get(tabela: str, filtro: str = "", select: str = "*") -> list:
    url = f"{SUPABASE_URL}/rest/v1/{tabela}?select={select}"
    if filtro:
        url += f"&{filtro}"
    try:
        r = requests.get(url, headers=_sb_hdr(), timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []

def _sb_upsert(tabela: str, payload: dict) -> bool:
    try:
        hdr = {**_sb_hdr(), "Prefer": "resolution=merge-duplicates"}
        r = requests.post(
            f"{SUPABASE_URL}/rest/v1/{tabela}",
            headers=hdr,
            json=payload,
            timeout=10,
        )
        return r.status_code in (200, 201)
    except Exception:
        return False

def _sb_delete(tabela: str, filtro: str) -> bool:
    try:
        r = requests.delete(
            f"{SUPABASE_URL}/rest/v1/{tabela}?{filtro}",
            headers=_sb_hdr(),
            timeout=10,
        )
        return r.status_code in (200, 204)
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Datas especiais e feriados
# ---------------------------------------------------------------------------

def _pascoa(ano: int) -> date:
    """Algoritmo de Butcher para calcular a Páscoa."""
    a = ano % 19
    b = ano // 100
    c = ano % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return date(ano, mes, dia)

def _datas_especiais(ano: int) -> list[dict]:
    """Retorna feriados pré-configurados com multiplicador e janela de alerta."""
    pascoa = _pascoa(ano)
    carnaval = pascoa - timedelta(days=47)
    sexta_santa = pascoa - timedelta(days=2)
    return [
        {"nome": "Réveillon",           "data": date(ano, 12, 31), "mult": 2.5, "janela": 45},
        {"nome": "Pré-Réveillon 30/12", "data": date(ano, 12, 30), "mult": 1.5, "janela": 15},
        {"nome": "Pré-Réveillon 29/12", "data": date(ano, 12, 29), "mult": 1.5, "janela": 15},
        {"nome": "Natal",               "data": date(ano, 12, 25), "mult": 2.0, "janela": 15},
        {"nome": "Carnaval",            "data": carnaval,          "mult": 2.0, "janela": 45},
        {"nome": "Sexta-feira Santa",   "data": sexta_santa,       "mult": 1.3, "janela": 15},
        {"nome": "Dia dos Namorados",   "data": date(ano, 6, 12),  "mult": 1.5, "janela": 15},
    ]

def _verificar_data_especial(data_show: str) -> dict | None:
    """Retorna info do feriado se a data_show cair em período de alerta."""
    try:
        d = date.fromisoformat(data_show)
    except (ValueError, TypeError):
        return None
    hoje = date.today()
    for feriado in _datas_especiais(d.year):
        if feriado["data"] == d:
            dias_restantes = (d - hoje).days
            if 0 <= dias_restantes <= feriado["janela"]:
                return {
                    "nome": feriado["nome"],
                    "multiplicador": feriado["mult"],
                    "dias_restantes": dias_restantes,
                }
    return None

# ---------------------------------------------------------------------------
# IA — análise de mensagens
# ---------------------------------------------------------------------------

def _groq_chat(mensagens: list, temperatura: float = 0) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada.")
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "openai/gpt-oss-20b",
            "messages": mensagens,
            "temperature": temperatura,
            "response_format": {"type": "json_object"},
        },
        timeout=30,
    )
    dados = resp.json()
    if resp.status_code != 200 or "choices" not in dados:
        print(f"Erro Groq ({resp.status_code}): {resp.text}")
        raise HTTPException(status_code=502, detail=f"Erro Groq ({resp.status_code}): {resp.text}")
    return json.loads(dados["choices"][0]["message"]["content"])

def analisar_com_ia(texto: str, perfil: str = "gestor") -> dict:
    regra_status = (
        "Regra de status:\n"
        "- 'Confirmado': mensagem com certeza absoluta de fechamento ('ta fechado', 'confirmado', 'pode marcar').\n"
        "- 'A confirmar': convite, sondagem ou orcamento em aberto.\n\n"
    )
    if perfil == "musico":
        prompt = (
            "Analise a mensagem para um MUSICO CONTRATADO. Foque em: data, horario, local, cache, passagem de som e dress code.\n"
            "NAO extraia dados de contratante ou clausulas contratuais.\n"
            "Topicos: PROPOSTA_SHOW | REPERTORIO | ASSUNTO_PESSOAL | OUTRO\n\n"
            + regra_status
            + "Exemplo: 'Fechado pro dia 10/05 no Bar X as 21h, passagem 19h, roupa preta, 400 reais'\n"
            '-> {"topico":"PROPOSTA_SHOW","status":"Confirmado","dia":10,"mes":5,"horario":"21:00","horario_passagem":"19:00","dress_code":"roupa preta","local":"Bar X","valor_cache":400}\n\n'
            f"Mensagem: {texto}\nJSON:"
        )
    else:
        prompt = (
            "Analise a mensagem para um GESTOR/PRODUTOR de shows.\n"
            "Topicos: PROPOSTA_SHOW | REPERTORIO | ASSUNTO_PESSOAL | OUTRO\n\n"
            + regra_status
            + "Exemplo: 'Oi, sou Joao do Pub Central, rola tocar dia 10/5 as 19h, 500 reais?'\n"
            '-> {"topico":"PROPOSTA_SHOW","status":"A confirmar","dia":10,"mes":5,"horario":"19:00","local":"Pub Central","valor_cache":500,"contratante":"Joao"}\n\n'
            f"Mensagem: {texto}\nJSON:"
        )
    ficha = _groq_chat([{"role": "user", "content": prompt}])

    # Calcula data completa
    data_texto = "PENDENTE"
    try:
        dia = int(ficha.get("dia"))
        mes = int(ficha.get("mes"))
        hoje = date.today()
        ano = hoje.year + 1 if (mes, dia) < (hoje.month, hoje.day) else hoje.year
        data_texto = f"{ano}-{mes:02d}-{dia:02d}"
        horario = str(ficha.get("horario") or "20:00")
        p = horario.split(":")
        ficha["_inicio"] = datetime(ano, mes, dia, int(p[0]), int(p[1]) if len(p) > 1 else 0)
    except (TypeError, ValueError):
        pass
    ficha["data"] = data_texto

    # Verifica data especial
    data_esp = _verificar_data_especial(data_texto)
    if data_esp:
        ficha["data_especial"] = data_esp

    return ficha

# ---------------------------------------------------------------------------
# Modelos Pydantic
# ---------------------------------------------------------------------------

class Mensagem(BaseModel):
    texto: str
    perfil: str = "gestor"
    user_id: str = "default"

class ConfigVendas(BaseModel):
    user_id: str = "default"
    nome_artista: str = "Seu Nome / Banda"
    nome_produtora: str = "Camila (Produção)"
    cidade_base: str = "Sua Cidade"
    bio: str = "Música ao vivo para bares, casamentos e eventos."
    cache_voz_violao: float = 500
    cache_duo: float = 900
    cache_banda: float = 1800
    adicional_som: float = 300
    regra_sinal: str = "30% na reserva e 70% no dia"

class ConfigMusico(BaseModel):
    user_id: str = "default"
    nome_artistico: str = "Seu Nome"
    cidade_base: str = "Sua Cidade"
    bio: str = "Músico freelancer disponível para shows e eventos."
    tarifa_km: float = 0.80
    raio_gratis_km: float = 30.0
    instrumentos: list = []

class ChatMsg(BaseModel):
    historico: list[dict] = []
    mensagem: str

class EscalaConvite(BaseModel):
    show_id: str
    musico_id: str | None = None
    nome_convidado: str
    instrumento_funcao: str
    cache_acordado: float = 0.0

class EscalaResposta(BaseModel):
    codigo: str
    aceitar: bool

# ---------------------------------------------------------------------------
# Endpoints principais
# ---------------------------------------------------------------------------

@app.get("/ping")
def ping():
    return {"status": "ok", "app": "MeuRoadie"}


@app.post("/analisar")
def analisar_texto(item: Mensagem):
    return analisar_com_ia(item.texto, item.perfil)


@app.post("/analisar-audio")
def analisar_audio(
    arquivo: UploadFile = File(...),
    perfil: str = Form("gestor"),
    user_id: str = Form("default"),
):
    caminho = os.path.join("temp", os.path.basename(arquivo.filename or "audio.ogg"))
    with open(caminho, "wb") as f:
        shutil.copyfileobj(arquivo.file, f)

    with open(caminho, "rb") as f:
        resp = requests.post(
            GROQ_WHISPER,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (os.path.basename(caminho), f, "audio/ogg")},
            data={"model": "whisper-large-v3-turbo", "language": "pt"},
            timeout=60,
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Erro Whisper: {resp.text}")
    texto = resp.json().get("text", "")
    if not texto:
        return {"erro": "Não foi possível transcrever o áudio."}
    ficha = analisar_com_ia(texto, perfil)
    ficha["transcricao"] = texto
    return ficha


@app.get("/datas-especiais")
def listar_datas_especiais(ano: int | None = None):
    """Retorna os feriados especiais do ano com multiplicador de cachê."""
    a = ano or date.today().year
    return _datas_especiais(a)


@app.get("/verificar-data")
def verificar_data(data: str):
    """Verifica se uma data (YYYY-MM-DD) é feriado especial dentro da janela de alerta."""
    resultado = _verificar_data_especial(data)
    return resultado or {"ok": True, "mensagem": "Data normal"}

# ---------------------------------------------------------------------------
# Config de Vendas (Gestor)
# ---------------------------------------------------------------------------

_CFG_PADRAO = {
    "nome_artista": "Seu Nome / Banda",
    "nome_produtora": "Camila (Produção)",
    "cidade_base": "Sua Cidade",
    "bio": "Música ao vivo para bares, casamentos e eventos.",
    "cache_voz_violao": 500,
    "cache_duo": 900,
    "cache_banda": 1800,
    "adicional_som": 300,
    "regra_sinal": "30% na reserva e 70% no dia",
}

def _carregar_cfg(user_id: str) -> dict:
    if _sb_ok():
        rows = _sb_get("config_vendas", f"id=eq.{user_id}", "dados")
        if rows:
            return {**_CFG_PADRAO, **(rows[0].get("dados") or {})}
    return dict(_CFG_PADRAO)

def _salvar_cfg(user_id: str, dados: dict) -> dict:
    atual = _carregar_cfg(user_id)
    atual.update(dados)
    if _sb_ok():
        _sb_upsert("config_vendas", {"id": user_id, "dados": atual})
    return atual

@app.get("/config")
def obter_config(user_id: str = "default"):
    return _carregar_cfg(user_id)

@app.post("/config")
def atualizar_config(item: ConfigVendas):
    dados = item.model_dump()
    uid = dados.pop("user_id", "default") or "default"
    return _salvar_cfg(uid, dados)

# ---------------------------------------------------------------------------
# Config do Músico
# ---------------------------------------------------------------------------

_CFG_MUSICO_PADRAO = {
    "nome_artistico": "Seu Nome",
    "cidade_base": "Sua Cidade",
    "bio": "Músico freelancer disponível para shows e eventos.",
    "tarifa_km": 0.80,
    "raio_gratis_km": 30.0,
    "instrumentos": [],
}

def _carregar_cfg_musico(user_id: str) -> dict:
    if _sb_ok():
        rows = _sb_get("perfis", f"id=eq.{user_id}", "config_musico,cidade_base,nome_artistico")
        if rows and rows[0].get("config_musico"):
            cfg = rows[0]["config_musico"] or {}
            cfg.setdefault("cidade_base", rows[0].get("cidade_base", ""))
            cfg.setdefault("nome_artistico", rows[0].get("nome_artistico", ""))
            return {**_CFG_MUSICO_PADRAO, **cfg}
    return dict(_CFG_MUSICO_PADRAO)

def _salvar_cfg_musico(user_id: str, dados: dict) -> dict:
    atual = _carregar_cfg_musico(user_id)
    atual.update(dados)
    if _sb_ok():
        _sb_upsert("perfis", {"id": user_id, "config_musico": atual})
    return atual

@app.get("/config-musico")
def obter_config_musico(user_id: str = "default"):
    return _carregar_cfg_musico(user_id)

@app.post("/config-musico")
def atualizar_config_musico(item: ConfigMusico):
    dados = item.model_dump()
    uid = dados.pop("user_id", "default") or "default"
    return _salvar_cfg_musico(uid, dados)

# ---------------------------------------------------------------------------
# Leads de Vendas
# ---------------------------------------------------------------------------

def _carregar_leads(user_id: str, origem: str = "gestor") -> list:
    if _sb_ok():
        rows = _sb_get(
            "leads_vendas",
            f"dados->>user_id=eq.{user_id}&dados->>origem=eq.{origem}&order=criado_em.asc",
            "id,dados",
        )
        return [{"id": r["id"], **(r.get("dados") or {})} for r in rows]
    return []

def _adicionar_lead(lead: dict) -> None:
    if _sb_ok():
        _sb_upsert("leads_vendas", {"id": lead["id"], "dados": lead})

def _remover_lead(lead_id: str) -> None:
    if _sb_ok():
        _sb_delete("leads_vendas", f"id=eq.{lead_id}")

@app.get("/leads")
def listar_leads(user_id: str = "default", origem: str = "gestor"):
    return _carregar_leads(user_id, origem)

@app.post("/leads/{lead_id}/consumir")
def consumir_lead(lead_id: str):
    _remover_lead(lead_id)
    return {"ok": True}

# ---------------------------------------------------------------------------
# Escala de músicos (Gestor ↔ Músico)
# ---------------------------------------------------------------------------

@app.post("/escala/convidar")
def convidar_musico(item: EscalaConvite):
    """Gestor convida músico para um show. Gera código único de convite."""
    codigo = str(uuid.uuid4())[:12].upper()
    payload = {
        "id": str(uuid.uuid4()),
        "show_id": item.show_id,
        "musico_id": item.musico_id,
        "nome_convidado": item.nome_convidado,
        "instrumento_funcao": item.instrumento_funcao,
        "cache_acordado": item.cache_acordado,
        "status_convite": "pendente",
        "status_repasse": "pendente",
        "codigo_convite": codigo,
        "criado_em": datetime.now().isoformat(),
    }
    if _sb_ok():
        _sb_upsert("show_escalas", payload)
    return {"codigo_convite": codigo, "escala": payload}

@app.get("/escala/convite/{codigo}")
def ver_convite(codigo: str):
    """Músico acessa detalhes do convite pelo código."""
    if _sb_ok():
        rows = _sb_get("show_escalas", f"codigo_convite=eq.{codigo}")
        if rows:
            return rows[0]
    raise HTTPException(status_code=404, detail="Convite não encontrado.")

@app.post("/escala/responder")
def responder_convite(item: EscalaResposta):
    """Músico aceita ou recusa o convite."""
    if not _sb_ok():
        raise HTTPException(status_code=503, detail="Banco não configurado.")
    novo_status = "confirmado" if item.aceitar else "recusado"
    rows = _sb_get("show_escalas", f"codigo_convite=eq.{item.codigo}")
    if not rows:
        raise HTTPException(status_code=404, detail="Convite não encontrado.")
    escala = rows[0]
    escala["status_convite"] = novo_status
    _sb_upsert("show_escalas", escala)
    return {"ok": True, "status": novo_status}

@app.get("/escala/show/{show_id}")
def listar_escala(show_id: str):
    """Lista todos os músicos escalados para um show."""
    if _sb_ok():
        return _sb_get("show_escalas", f"show_id=eq.{show_id}")
    return []

# ---------------------------------------------------------------------------
# Chat de orçamento — Gestor (/orcamento)
# ---------------------------------------------------------------------------

def _chat_gestor(user_id: str, item: ChatMsg) -> dict:
    cfg = _carregar_cfg(user_id)
    hoje = date.today().strftime("%Y-%m-%d")
    system = (
        f"Voce e {cfg['nome_produtora']}, producao executiva de {cfg['nome_artista']} (base: {cfg['cidade_base']}).\n"
        f"Hoje e {hoje}. Responda em portugues, de forma simpatica e objetiva (max 3 frases).\n\n"
        "TABELA DE PRECOS:\n"
        f"- Voz e Violao: R$ {cfg['cache_voz_violao']}\n"
        f"- Duo: R$ {cfg['cache_duo']}\n"
        f"- Banda Completa: R$ {cfg['cache_banda']}\n"
        f"- Adicional de som proprio: + R$ {cfg['adicional_som']}\n"
        f"- Pagamento: {cfg['regra_sinal']}\n\n"
        "ROTEIRO (1 etapa por vez):\n"
        "1) Peca DATA e CIDADE/LOCAL.\n"
        "2) Peca FORMATO e se ha som no local.\n"
        "3) Apresente orcamento e peca NOME e WHATSAPP para pre-reserva de 24h.\n"
        "DESCONTO: registre como 'Em negociacao' sem ceder.\n\n"
        "Responda APENAS em JSON: "
        '{"resposta": "...", "lead": null}\n'
        "Quando tiver DATA, LOCAL, NOME e WHATSAPP, preencha lead:\n"
        '{"resposta":"...","lead":{"contratante":"Nome","telefone_contato":"Zap","data":"YYYY-MM-DD","horario":"20:00","local":"Local","valor_cache":500,"formato":"Voz e Violao","status":"A confirmar","origem":"gestor"}}'
    )
    msgs = [{"role": "system", "content": system}]
    for m in item.historico[-10:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append(m)
    msgs.append({"role": "user", "content": item.mensagem})
    resultado = _groq_chat(msgs, temperatura=0.3)
    lead = resultado.get("lead")
    if isinstance(lead, dict) and lead.get("contratante") and lead.get("local"):
        lead["id"] = str(uuid.uuid4())[:8]
        lead["user_id"] = user_id
        lead.setdefault("origem", "gestor")
        lead["criado_em"] = datetime.now().isoformat()
        _adicionar_lead(lead)
    return resultado

@app.post("/chat-orcamento")
@app.post("/chat-orcamento/{user_id}")
def chat_orcamento(item: ChatMsg, user_id: str = "default"):
    return _chat_gestor(user_id, item)

# ---------------------------------------------------------------------------
# Chat de orçamento — Músico (/musico)
# ---------------------------------------------------------------------------

def _chat_musico(user_id: str, item: ChatMsg) -> dict:
    cfg = _carregar_cfg_musico(user_id)
    hoje = date.today().strftime("%Y-%m-%d")
    insts = cfg.get("instrumentos", [])
    tabela = "\n".join(
        f"- {i.get('nome','?')}: R$ {i.get('cache', 0)}"
        + (f" ({i.get('obs','')})" if i.get("obs") else "")
        for i in insts
    ) or "- Consultar disponibilidade"

    system = (
        f"Voce e o assistente de agenda de {cfg.get('nome_artistico','o artista')} (base: {cfg.get('cidade_base','')}).\n"
        f"Hoje e {hoje}. Responda em portugues, de forma direta (max 3 frases).\n\n"
        "SERVICOS DISPONIVEIS:\n"
        f"{tabela}\n"
        f"Deslocamento: gratis ate {cfg.get('raio_gratis_km',30)}km, depois R$ {cfg.get('tarifa_km',0.80)}/km.\n\n"
        "ROTEIRO:\n"
        "1) Peca DATA e CIDADE do evento.\n"
        "2) Peca qual instrumento/servico e se ha som no local.\n"
        "3) Informe o valor (cache + deslocamento se necessario) e peca NOME e WHATSAPP.\n\n"
        "Responda APENAS em JSON: "
        '{"resposta": "...", "lead": null}\n'
        "Quando tiver DATA, LOCAL, NOME e WHATSAPP, preencha lead:\n"
        '{"resposta":"...","lead":{"contratante":"Nome","telefone_contato":"Zap","data":"YYYY-MM-DD","horario":"20:00","local":"Local","valor_cache":400,"instrumento":"Guitarra","status":"A confirmar","origem":"musico"}}'
    )
    msgs = [{"role": "system", "content": system}]
    for m in item.historico[-10:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append(m)
    msgs.append({"role": "user", "content": item.mensagem})
    resultado = _groq_chat(msgs, temperatura=0.3)
    lead = resultado.get("lead")
    if isinstance(lead, dict) and lead.get("contratante") and lead.get("local"):
        lead["id"] = str(uuid.uuid4())[:8]
        lead["user_id"] = user_id
        lead.setdefault("origem", "musico")
        lead["criado_em"] = datetime.now().isoformat()
        _adicionar_lead(lead)
    return resultado

@app.post("/chat-musico")
@app.post("/chat-musico/{user_id}")
def chat_musico(item: ChatMsg, user_id: str = "default"):
    return _chat_musico(user_id, item)

# ---------------------------------------------------------------------------
# Páginas HTML públicas
# ---------------------------------------------------------------------------

def _html_chat(
    user_id: str,
    titulo: str,
    subtitulo: str,
    cor_primaria: str,
    cor_fundo: str,
    endpoint: str,
    saudacao: str,
) -> str:
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>{titulo}</title>
  <style>
    *{{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;}}
    body{{margin:0;background:{cor_fundo};color:#f3f0fa;display:flex;justify-content:center;min-height:100vh;}}
    .c{{width:100%;max-width:520px;display:flex;flex-direction:column;height:100vh;background:#1A1D24;}}
    .h{{padding:18px 20px;background:{cor_primaria};}}
    .h h1{{margin:0;font-size:20px;}}
    .h p{{margin:4px 0 0;font-size:13px;opacity:.9;}}
    .chat{{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px;}}
    .msg{{max-width:82%;padding:10px 14px;border-radius:14px;font-size:14px;line-height:1.4;white-space:pre-wrap;}}
    .bot{{align-self:flex-start;background:#261c3a;border-bottom-left-radius:4px;}}
    .usr{{align-self:flex-end;background:{cor_primaria};border-bottom-right-radius:4px;}}
    .ia{{display:flex;gap:8px;padding:12px;background:#0F1115;border-top:1px solid #2d2145;}}
    input{{flex:1;padding:12px;border-radius:24px;border:1px solid #3c2c5c;background:#1e1630;color:#fff;font-size:14px;outline:none;}}
    button{{padding:0 18px;border-radius:24px;border:none;background:{cor_primaria};color:#fff;font-weight:bold;cursor:pointer;}}
    button:disabled{{opacity:.5;}}
  </style>
</head>
<body>
  <div class="c">
    <div class="h"><h1>{titulo}</h1><p>{subtitulo}</p></div>
    <div class="chat" id="chat">
      <div class="msg bot">{saudacao}</div>
    </div>
    <form class="ia" id="form">
      <input id="msg" placeholder="Digite sua mensagem..." autocomplete="off" required/>
      <button id="btn" type="submit">Enviar</button>
    </form>
  </div>
  <script>
    const chat=document.getElementById('chat'),form=document.getElementById('form'),
          inp=document.getElementById('msg'),btn=document.getElementById('btn');
    const hist=[];
    function add(t,c){{const d=document.createElement('div');d.className='msg '+c;d.textContent=t;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;}}
    form.addEventListener('submit',async e=>{{
      e.preventDefault();const t=inp.value.trim();if(!t)return;
      inp.value='';add(t,'usr');btn.disabled=true;
      try{{
        const r=await fetch('{endpoint}',{{method:'POST',headers:{{'Content-Type':'application/json'}},
          body:JSON.stringify({{historico:hist,mensagem:t}})}});
        const d=await r.json();const res=d.resposta||'Não consegui processar agora.';
        hist.push({{role:'user',content:t}});hist.push({{role:'assistant',content:res}});add(res,'bot');
      }}catch{{add('Erro de conexão. Tente novamente.','bot');}}
      btn.disabled=false;inp.focus();
    }});
  </script>
</body>
</html>"""

@app.get("/orcamento", response_class=HTMLResponse)
@app.get("/orcamento/{user_id}", response_class=HTMLResponse)
def pagina_orcamento(user_id: str = "default"):
    cfg = _carregar_cfg(user_id)
    return HTMLResponse(_html_chat(
        user_id=user_id,
        titulo=f"🎸 {cfg['nome_artista']}",
        subtitulo=f"{cfg['bio']} • {cfg['cidade_base']}",
        cor_primaria="#F59E0B",
        cor_fundo="#0F1115",
        endpoint=f"/chat-orcamento/{user_id}",
        saudacao=(
            f"Olá! Aqui é {cfg['nome_produtora']}, da produção de {cfg['nome_artista']}. 😊\n"
            "Para consultar a agenda e montar seu orçamento, qual é a data e a cidade/local do evento?"
        ),
    ))

@app.get("/musico", response_class=HTMLResponse)
@app.get("/musico/{user_id}", response_class=HTMLResponse)
def pagina_musico(user_id: str = "default"):
    cfg = _carregar_cfg_musico(user_id)
    nome = cfg.get("nome_artistico", "o artista")
    cidade = cfg.get("cidade_base", "")
    return HTMLResponse(_html_chat(
        user_id=user_id,
        titulo=f"🎵 {nome}",
        subtitulo=f"Agenda e disponibilidade • {cidade}",
        cor_primaria="#06B6D4",
        cor_fundo="#0F1115",
        endpoint=f"/chat-musico/{user_id}",
        saudacao=(
            f"Olá! Aqui é a agenda de {nome}. 😊\n"
            "Para verificar disponibilidade e valores, qual é a data e a cidade do seu evento?"
        ),
    ))
