from datetime import date, datetime, timedelta
import json
import os
import shutil
import uuid
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="API do Assistente de Shows")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SHOWS_DIR = "shows"
os.makedirs("temp", exist_ok=True)
os.makedirs(SHOWS_DIR, exist_ok=True)

# Chave configurada via variavel de ambiente (ex.: no painel do Render)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class Mensagem(BaseModel):
    texto: str
    perfil: str = "gestor"


def limpar(texto):
    for c in '\\/:*?"<>| ':
        texto = texto.replace(c, "_")
    return texto


def analisar_com_ia(texto, perfil="gestor"):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no servidor.")
    regra_status = (
        "Regra de status:\n"
        "- 'Confirmado': se a mensagem der certeza de que o show/trabalho esta fechado (ex: 'ta fechado', 'confirmado', 'pode marcar', 'certo pro dia X').\n"
        "- 'A confirmar': se ainda for convite, orcamento ou sondagem de disponibilidade.\n\n"
    )
    if perfil == "musico":
        prompt = (
            "Voce analisa mensagens de WhatsApp para um musico contratado/freelancer.\n"
            "Foque apenas no trabalho de palco: data, horario, local, cache do musico e detalhes tecnicos (passagem de som, dress code). Nao precisa extrair dados de contrato ou contratante.\n"
            "Regras de topico:\n"
            "- PROPOSTA_SHOW: convite ou confirmacao de trabalho/show.\n"
            "- REPERTORIO: musicas, setlist, cifras, MP3.\n"
            "- ASSUNTO_PESSOAL: conversa pessoal sem relacao com show.\n"
            "- OUTRO: outros assuntos.\n\n"
            + regra_status +
            "Exemplo:\n"
            "Mensagem: 'Fala irmao, ta fechado pro dia 10/05 no Pub Central as 21h, passagem as 19h, roupa preta, cache 400'\n"
            'JSON: {"topico": "PROPOSTA_SHOW", "status": "Confirmado", "dia": 10, "mes": 5, "horario": "21:00", "horario_passagem": "19:00", "dress_code": "roupa preta", "local": "Pub Central", "valor_cache": 400}\n\n'
            "Extraia APENAS em JSON valido (use 'PENDENTE' se faltar dado principal):\n"
            f"Mensagem: {texto}"
        )
    else:
        prompt = (
            "Voce analisa mensagens de WhatsApp para um gestor/produtor de shows.\n"
            "Regras de topico:\n"
            "- PROPOSTA_SHOW: convite ou conversa sobre tocar/show com data, local ou pagamento.\n"
            "- REPERTORIO: musicas, setlist, cifras, MP3.\n"
            "- ASSUNTO_PESSOAL: conversa pessoal sem relacao com show.\n"
            "- OUTRO: outros assuntos.\n\n"
            + regra_status +
            "Exemplo:\n"
            "Mensagem: 'E ai mano, aqui e o Joao do Pub Central, rola tocar dia 10 do 5 as 19h, pago 500 de cache?'\n"
            'JSON: {"topico": "PROPOSTA_SHOW", "status": "A confirmar", "dia": 10, "mes": 5, "horario": "19:00", "local": "Pub Central", "valor_cache": 500, "contratante": "Joao"}\n\n'
            "Extraia APENAS em JSON valido (use 'PENDENTE' se faltar algum campo, inclusive contratante):\n"
            f"Mensagem: {texto}"
        )

    resp = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        },
        timeout=30,
    )
    dados = resp.json()
    if resp.status_code != 200 or "choices" not in dados:
        print(f"Erro Groq ({resp.status_code}): {resp.text}")
        raise HTTPException(status_code=502, detail=f"Erro Groq ({resp.status_code}): {resp.text}")

    ficha = json.loads(dados["choices"][0]["message"]["content"])

    # Calcula a data completa
    data_texto = "PENDENTE"
    inicio_evento = None
    try:
        dia = int(ficha.get("dia"))
        mes = int(ficha.get("mes"))
        hoje = date.today()
        ano = hoje.year + 1 if (mes, dia) < (hoje.month, hoje.day) else hoje.year
        data_texto = f"{ano}-{mes:02d}-{dia:02d}"
        horario = str(ficha.get("horario") or "20:00")
        partes = horario.split(":")
        hora = int(partes[0]) if len(partes) == 2 else 20
        minuto = int(partes[1]) if len(partes) == 2 else 0
        inicio_evento = datetime(ano, mes, dia, hora, minuto)
    except (TypeError, ValueError):
        pass

    ficha["data"] = data_texto

    # Organiza pasta e arquivos se for proposta de show
    if ficha.get("topico") == "PROPOSTA_SHOW":
        local_show = str(ficha.get("local") or "Sem_Local")
        pasta = os.path.join(SHOWS_DIR, f"{data_texto}_{limpar(local_show)}")
        os.makedirs(pasta, exist_ok=True)

        with open(os.path.join(pasta, "detalhes.txt"), "w", encoding="utf-8") as f:
            f.write(f"Data: {data_texto}\n")
            f.write(f"Horario: {ficha.get('horario')}\n")
            f.write(f"Local: {local_show}\n")
            f.write(f"Cache: {ficha.get('valor_cache')}\n\n")
            f.write(f"Texto:\n{texto}\n")

        if inicio_evento:
            fim_evento = inicio_evento + timedelta(hours=2)
            ics = (
                "BEGIN:VCALENDAR\nVERSION:2.0\nPRODID:-//Assistente Shows//PT-BR\nBEGIN:VEVENT\n"
                f"UID:{data_texto}-{limpar(local_show)}@assistente\n"
                f"DTSTAMP:{datetime.now().strftime('%Y%m%dT%H%M%S')}\n"
                f"DTSTART:{inicio_evento.strftime('%Y%m%dT%H%M%S')}\n"
                f"DTEND:{fim_evento.strftime('%Y%m%dT%H%M%S')}\n"
                f"SUMMARY:Show - {local_show} (Cache: {ficha.get('valor_cache')})\n"
                f"LOCATION:{local_show}\nDESCRIPTION:{texto}\n"
                "BEGIN:VALARM\nTRIGGER:-P1D\nACTION:DISPLAY\n"
                "DESCRIPTION:Lembrete de show amanha!\nEND:VALARM\nEND:VEVENT\nEND:VCALENDAR\n"
            )
            caminho_ics = os.path.join(pasta, "evento.ics")
            with open(caminho_ics, "w", encoding="utf-8") as f:
                f.write(ics)
            ficha["ics"] = caminho_ics

        ficha["pasta"] = pasta

    return ficha


def ler_detalhes(pasta):
    caminho = os.path.join(pasta, "detalhes.txt")
    if not os.path.exists(caminho):
        return {}
    dados = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            if ":" in linha:
                chave, _, valor = linha.partition(":")
                dados[chave.strip().lower()] = valor.strip()
    return dados


# --- ENDPOINTS ---

@app.get("/shows")
def listar_shows():
    resultado = []
    if not os.path.exists(SHOWS_DIR):
        return resultado
    for nome_pasta in sorted(os.listdir(SHOWS_DIR), reverse=True):
        caminho = os.path.join(SHOWS_DIR, nome_pasta)
        if os.path.isdir(caminho):
            detalhes = ler_detalhes(caminho)
            resultado.append({
                "id": nome_pasta,
                "data": detalhes.get("data", "PENDENTE"),
                "horario": detalhes.get("horario", "PENDENTE"),
                "local": detalhes.get("local", "PENDENTE"),
                "cache": detalhes.get("cache", "PENDENTE"),
                "tem_ics": os.path.exists(os.path.join(caminho, "evento.ics")),
            })
    return resultado


@app.get("/shows/{show_id}")
def detalhe_show(show_id: str):
    caminho = os.path.join(SHOWS_DIR, show_id)
    if not os.path.isdir(caminho):
        return {"erro": "Show não encontrado"}
    detalhes = ler_detalhes(caminho)
    detalhes["id"] = show_id
    detalhes["tem_ics"] = os.path.exists(os.path.join(caminho, "evento.ics"))
    return detalhes


@app.post("/analisar")
def analisar_texto(item: Mensagem):
    return analisar_com_ia(item.texto, item.perfil)


@app.post("/analisar-audio")
def analisar_audio(arquivo: UploadFile = File(...), perfil: str = Form("gestor")):
    caminho_temp = os.path.join("temp", os.path.basename(arquivo.filename or "audio.ogg"))
    with open(caminho_temp, "wb") as f:
        shutil.copyfileobj(arquivo.file, f)

    # Transcreve com Whisper do Groq
    with open(caminho_temp, "rb") as f:
        resp = requests.post(
            GROQ_WHISPER_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (os.path.basename(caminho_temp), f, "audio/ogg")},
            data={"model": "whisper-large-v3-turbo", "language": "pt"},
            timeout=60,
        )

    if resp.status_code != 200:
        print(f"Erro Groq Whisper ({resp.status_code}): {resp.text}")
        raise HTTPException(status_code=502, detail=f"Erro Groq Whisper ({resp.status_code}): {resp.text}")

    texto = resp.json().get("text", "")
    if not texto:
        return {"erro": "Não foi possível transcrever o áudio."}

    ficha = analisar_com_ia(texto, perfil)
    ficha["transcricao"] = texto
    return ficha


@app.get("/ping")
def ping():
    return {"status": "ok"}


# --- PAGINA DE VENDAS & BOT DA PRODUCAO ---

CONFIG_FILE = "config_vendas.json"
LEADS_FILE = "leads_vendas.json"
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")


def _supabase_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }


def _supabase_ativo():
    return bool(SUPABASE_URL and SUPABASE_KEY)

CONFIG_PADRAO = {
    "nome_artista": "Seu Nome / Banda",
    "nome_produtora": "Camila (Produção)",
    "cidade_base": "Sua Cidade",
    "bio": "Música ao vivo com repertório personalizado para bares, casamentos e eventos.",
    "cache_voz_violao": 500,
    "cache_duo": 900,
    "cache_banda": 1800,
    "adicional_som": 300,
    "regra_sinal": "30% na reserva e 70% no dia do evento",
}


def _carregar_raiz_config():
    if _supabase_ativo():
        try:
            r = requests.get(
                f"{SUPABASE_URL}/rest/v1/config_vendas?id=eq.1&select=dados",
                headers=_supabase_headers(),
                timeout=10,
            )
            if r.status_code == 200 and r.json():
                return r.json()[0].get("dados") or {}
        except Exception:
            pass
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def carregar_config(user_id: str = "default"):
    raiz = _carregar_raiz_config()
    usuarios = raiz.get("usuarios")
    if isinstance(usuarios, dict) and user_id in usuarios:
        return {**CONFIG_PADRAO, **usuarios[user_id]}
    if user_id == "default":
        return {**CONFIG_PADRAO, **{k: v for k, v in raiz.items() if k != "usuarios"}}
    return dict(CONFIG_PADRAO)


def salvar_config(dados: dict, user_id: str = "default"):
    raiz = _carregar_raiz_config()
    usuarios = raiz.get("usuarios")
    if not isinstance(usuarios, dict):
        usuarios = {}
    atual = carregar_config(user_id)
    atual.update(dados)
    usuarios[user_id] = atual
    raiz["usuarios"] = usuarios
    if _supabase_ativo():
        try:
            headers = {**_supabase_headers(), "Prefer": "resolution=merge-duplicates"}
            requests.post(
                f"{SUPABASE_URL}/rest/v1/config_vendas",
                headers=headers,
                json={"id": 1, "dados": raiz},
                timeout=10,
            )
        except Exception:
            pass
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(raiz, f, ensure_ascii=False, indent=2)
    return atual


def carregar_leads(user_id: str | None = None):
    todos = []
    if _supabase_ativo():
        try:
            r = requests.get(
                f"{SUPABASE_URL}/rest/v1/leads_vendas?select=id,dados&order=criado_em.asc",
                headers=_supabase_headers(),
                timeout=10,
            )
            if r.status_code == 200:
                todos = [{"id": row["id"], **(row.get("dados") or {})} for row in r.json()]
        except Exception:
            pass
    if not todos and os.path.exists(LEADS_FILE):
        try:
            with open(LEADS_FILE, encoding="utf-8") as f:
                todos = json.load(f)
        except Exception:
            pass
    if user_id:
        return [l for l in todos if l.get("user_id", "default") == user_id]
    return todos


def adicionar_lead(lead: dict):
    if _supabase_ativo():
        try:
            r = requests.post(
                f"{SUPABASE_URL}/rest/v1/leads_vendas",
                headers=_supabase_headers(),
                json={"id": lead["id"], "dados": lead},
                timeout=10,
            )
            if r.status_code in (200, 201):
                return
        except Exception:
            pass
    leads = carregar_leads()
    leads.append(lead)
    with open(LEADS_FILE, "w", encoding="utf-8") as f:
        json.dump(leads, f, ensure_ascii=False, indent=2)


def remover_lead(lead_id: str):
    if _supabase_ativo():
        try:
            requests.delete(
                f"{SUPABASE_URL}/rest/v1/leads_vendas?id=eq.{lead_id}",
                headers=_supabase_headers(),
                timeout=10,
            )
        except Exception:
            pass
    if os.path.exists(LEADS_FILE):
        try:
            with open(LEADS_FILE, encoding="utf-8") as f:
                leads = json.load(f)
            restantes = [l for l in leads if l.get("id") != lead_id]
            with open(LEADS_FILE, "w", encoding="utf-8") as f:
                json.dump(restantes, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


class ConfigVendas(BaseModel):
    user_id: str = "default"
    nome_artista: str = "Seu Nome / Banda"
    nome_produtora: str = "Camila (Produção)"
    cidade_base: str = "Sua Cidade"
    bio: str = "Música ao vivo com repertório personalizado para bares, casamentos e eventos."
    cache_voz_violao: float = 500
    cache_duo: float = 900
    cache_banda: float = 1800
    adicional_som: float = 300
    regra_sinal: str = "30% na reserva e 70% no dia do evento"


class ChatOrcamento(BaseModel):
    historico: list[dict] = []
    mensagem: str


@app.get("/config")
def obter_config(user_id: str = "default"):
    return carregar_config(user_id)


@app.post("/config")
def atualizar_config(item: ConfigVendas):
    dados = item.model_dump()
    uid = dados.pop("user_id", "default") or "default"
    return salvar_config(dados, uid)


@app.get("/leads")
def listar_leads(user_id: str = "default"):
    return carregar_leads(user_id)


@app.post("/leads/{lead_id}/consumir")
def consumir_lead(lead_id: str):
    remover_lead(lead_id)
    return {"ok": True}


@app.post("/chat-orcamento")
@app.post("/chat-orcamento/{user_id}")
def chat_orcamento(item: ChatOrcamento, user_id: str = "default"):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada.")
    cfg = carregar_config(user_id)
    hoje_str = date.today().strftime("%Y-%m-%d")
    system_prompt = (
        f"Voce e {cfg['nome_produtora']}, da producao executiva/booking de {cfg['nome_artista']} (base em {cfg['cidade_base']}).\n"
        f"Hoje e {hoje_str}. Responda sempre em portugues do Brasil, de forma simpatica, profissional e objetiva (maximo 3 frases por resposta).\n\n"
        "TABELA DE PRECOS DA PRODUCAO:\n"
        f"- Voz e Violao: R$ {cfg['cache_voz_violao']}\n"
        f"- Duo: R$ {cfg['cache_duo']}\n"
        f"- Banda Completa: R$ {cfg['cache_banda']}\n"
        f"- Adicional de som proprio (se o local nao tiver PA): + R$ {cfg['adicional_som']}\n"
        f"- Regra de pagamento: {cfg['regra_sinal']}\n\n"
        "ROTEIRO DE ATENDIMENTO (1 etapa por vez, sem interrogatorio longo):\n"
        "1) Cumprimente como producao e pergunte a DATA e a CIDADE/LOCAL do evento.\n"
        "2) Depois pergunte o FORMATO desejado (Voz e Violao, Duo ou Banda) e se o local ja possui SOM.\n"
        "3) Apresente o orcamento somando formato + som (se precisar) + regra de sinal, e peca NOME COMPLETO e WHATSAPP para deixar uma pre-reserva de 24h.\n"
        "BLINDAGEM DE DESCONTO: Se pedirem desconto, diga com elegancia que essa ja e a tabela comercial da producao, mas que voce pode registrar a proposta como 'Em negociacao' para o artista avaliar.\n\n"
        "IMPORTANTE: Responda APENAS em JSON valido neste formato:\n"
        '{"resposta": "sua mensagem para o cliente", "lead": null}\n'
        "Quando o cliente ja tiver informado DATA, LOCAL/CIDADE, NOME e WHATSAPP (ou confirmado interesse na pre-reserva com esses dados), preencha 'lead' assim (use status 'Confirmado' apenas se ele der certeza absoluta de fechar na hora, senao 'A confirmar'):\n"
        '{"resposta": "...", "lead": {"contratante": "Nome", "telefone_contato": "WhatsApp", "data": "YYYY-MM-DD", "horario": "20:00", "local": "Local/Cidade", "valor_cache": 500, "formato": "Voz e Violao", "status": "A confirmar"}}'
    )

    mensagens = [{"role": "system", "content": system_prompt}]
    for m in item.historico[-10:]:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role in ("user", "assistant") and content:
            mensagens.append({"role": role, "content": content})
    mensagens.append({"role": "user", "content": item.mensagem})

    resp = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/gpt-oss-20b",
            "messages": mensagens,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        },
        timeout=30,
    )
    dados = resp.json()
    if resp.status_code != 200 or "choices" not in dados:
        raise HTTPException(status_code=502, detail=f"Erro Groq: {resp.text}")

    resultado = json.loads(dados["choices"][0]["message"]["content"])
    lead = resultado.get("lead")
    if isinstance(lead, dict) and lead.get("contratante") and lead.get("local"):
        lead["id"] = str(uuid.uuid4())[:8]
        lead["user_id"] = user_id
        lead["criado_em"] = datetime.now().isoformat()
        adicionar_lead(lead)

    return resultado


@app.get("/orcamento", response_class=HTMLResponse)
@app.get("/orcamento/{user_id}", response_class=HTMLResponse)
def pagina_orcamento(user_id: str = "default"):
    cfg = carregar_config(user_id)
    nome_artista = cfg["nome_artista"]
    nome_produtora = cfg["nome_produtora"]
    bio = cfg["bio"]
    cidade = cfg["cidade_base"]
    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Orçamento — {nome_artista}</title>
  <style>
    * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
    body {{ margin: 0; background: #0f0a1a; color: #f3f0fa; display: flex; justify-content: center; min-height: 100vh; }}
    .container {{ width: 100%; max-width: 520px; display: flex; flex-direction: column; height: 100vh; background: #181126; }}
    .header {{ padding: 18px 20px; background: linear-gradient(135deg, #6a0dad, #4b0082); }}
    .header h1 {{ margin: 0; font-size: 20px; }}
    .header p {{ margin: 4px 0 0; font-size: 13px; opacity: 0.9; }}
    .chat {{ flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
    .msg {{ max-width: 82%; padding: 10px 14px; border-radius: 14px; font-size: 14px; line-height: 1.4; white-space: pre-wrap; }}
    .bot {{ align-self: flex-start; background: #261c3a; border-bottom-left-radius: 4px; }}
    .user {{ align-self: flex-end; background: #6a0dad; border-bottom-right-radius: 4px; }}
    .input-area {{ display: flex; gap: 8px; padding: 12px; background: #120c1d; border-top: 1px solid #2d2145; }}
    input {{ flex: 1; padding: 12px; border-radius: 24px; border: 1px solid #3c2c5c; background: #1e1630; color: #fff; font-size: 14px; outline: none; }}
    button {{ padding: 0 18px; border-radius: 24px; border: none; background: #8a2be2; color: #fff; font-weight: bold; cursor: pointer; }}
    button:disabled {{ opacity: 0.5; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>🎸 {nome_artista}</h1>
      <p>{bio} • {cidade}</p>
    </div>
    <div class="chat" id="chat">
      <div class="msg bot">Olá! Aqui é {nome_produtora}, da produção de {nome_artista}. Tudo bem? 😊\nPara eu consultar a agenda e montar seu orçamento, qual é a data e a cidade/local do evento?</div>
    </div>
    <form class="input-area" id="form">
      <input id="msg" placeholder="Digite sua mensagem..." autocomplete="off" required />
      <button id="btn" type="submit">Enviar</button>
    </form>
  </div>
  <script>
    const chat = document.getElementById('chat');
    const form = document.getElementById('form');
    const input = document.getElementById('msg');
    const btn = document.getElementById('btn');
    const historico = [];

    function addMsg(texto, tipo) {{
      const div = document.createElement('div');
      div.className = 'msg ' + tipo;
      div.textContent = texto;
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }}

    form.addEventListener('submit', async (e) => {{
      e.preventDefault();
      const texto = input.value.trim();
      if (!texto) return;
      input.value = '';
      addMsg(texto, 'user');
      btn.disabled = true;
      try {{
        const resp = await fetch('/chat-orcamento/{user_id}', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ historico, mensagem: texto }})
        }});
        const dados = await resp.json();
        const resposta = dados.resposta || 'Desculpe, não consegui processar agora.';
        historico.push({{ role: 'user', content: texto }});
        historico.push({{ role: 'assistant', content: resposta }});
        addMsg(resposta, 'bot');
      }} catch (err) {{
        addMsg('Erro de conexão. Tente novamente em instantes.', 'bot');
      }}
      btn.disabled = false;
      input.focus();
    }});
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)

