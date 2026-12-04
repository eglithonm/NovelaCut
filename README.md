# NovelaCut Studio

Aplicação híbrida para transformar vídeos horizontais (16:9) de novelas (3 a 20 minutos) em uma série estritamente sequencial de vídeos verticais (9:16, 1080×1920) prontos para publicação no TikTok (`01_Parte_1_de_N.mp4`, `02_Parte_2_de_N.mp4`, ...).

## Arquitetura Híbrida

- **Raiz do repositório (`/src`)**: Front-end Web em React + TypeScript + Tailwind CSS (roda direto no Google AI Studio Preview e faz deploy imediato na **Vercel**).
  - **Modo Preview Interativo (100% no navegador)**: Carregue qualquer vídeo 16:9 local via `URL.createObjectURL`, visualize a divisão sequencial por Programação Dinâmica (60s–120s), ajuste cortes na timeline, inspecione o enquadramento 9:16 com Safe Zones do TikTok, selo `PARTE X/N`, gancho de continuidade e legendas dinâmicas.
  - **Modo Produção (Conectado ao Backend Python)**: Informe a URL do servidor (`http://localhost:8000` ou túnel HTTPS do Google Colab), valide o status via `GET /health` e dispare a renderização real com detecção de cenas, Faster-Whisper, Active Speaker Detection (ASD), Câmera Virtual 9:16, legendas `.ass` e normalização EBU R128 (`-14 LUFS`).
- **Motor Python (`/backend`)**: Pipeline DAG completo com FastAPI, checkpointing idempotente por hash, SQLite WAL e testes automatizados.

---

## 1. Subir o Front-end no GitHub + Vercel

1. Envie este repositório para o GitHub.
2. Acesse [vercel.com](https://vercel.com), clique em **Add New Project** e importe o repositório.
3. Mantenha o diretório raiz (`.`), preset **Vite**, comando de build `npm run build` e saída `dist`.
4. Clique em **Deploy**. O modo Preview Interativo já funcionará imediatamente na URL pública da Vercel.

---

## 2. Rodar o Motor Python (Modo Produção)

### Opção A — Gratuitamente no Google Colab (GPU NVIDIA T4)
1. Abra o [Google Colab](https://colab.research.google.com) e selecione **Ambiente de execução → Alterar tipo de ambiente → GPU T4**.
2. Execute em uma célula:
```bash
!git clone https://github.com/SEU_USUARIO/SEU_REPOSITORIO.git novelacut
%cd novelacut/backend
!python rodar_no_colab.py
```
3. Copie a URL `https://....trycloudflare.com` exibida no terminal do Colab e cole no campo **URL do Servidor de Processamento** na aba **Servidor Python** do site.

### Opção B — Localmente no seu computador
```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000
```
Depois conecte o site em `http://localhost:8000`.

## 3. Testes Automatizados
- Front-end (Segmentador DP): `npx tsx --test src/utils/segmentation.test.ts`
- Back-end Python: `cd backend && pytest tests/`
