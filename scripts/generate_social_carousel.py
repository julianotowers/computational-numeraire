"""Generate LinkedIn PDF Carousel & X/Twitter visual assets using Nano Banana 3
(`models/gemini-nano-banana-3`) via the Gemini REST API.

Produces:
  - social/pt/slide_01.png .. slide_06.png  (4:5, 2K)
  - social/en/slide_01.png .. slide_06.png  (4:5, 2K)
  - social/linkedin-carousel-pt.pdf         (6-page LinkedIn document carousel)
  - social/linkedin-carousel-en.pdf         (6-page LinkedIn document carousel)
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOCIAL_DIR = ROOT / "social"
MODEL = "models/gemini-nano-banana-3"

STYLE_BIBLE = (
    "Editorial science magazine infographic slide (Quanta Magazine meets The Economist aesthetic). "
    "Deep midnight-navy background (#0B132B) with subtle geometric grid texture, crisp warm-gold (#F4B942), "
    "teal (#2EC4B6), and muted coral (#E76F51) accents. Clean modern geometric sans-serif typography, "
    "generous negative space, razor-sharp vector-like illustration, high legibility for mobile LinkedIn carousel. "
    "No watermarks, no cluttered paragraphs, exact spelling of every requested text string."
)

SLIDES_PT = [
    (
        "slide_01",
        f"{STYLE_BIBLE} Vertical 4:5 LinkedIn carousel cover slide (01 / 06 top-right in small muted text). "
        "Central editorial illustration: a serene minimalist stylized island viewed from above surrounded by dark ocean lines, "
        "with 5 distinct minimalist icons arranged in a pentagon connected by tangled glowing dotted arrows showing blocked barter: "
        "a fish, a loaf of bread, an iron anvil, a wooden log, and woven cloth. No coins anywhere. "
        "Bold crisp headline at top in white and gold: 'POR QUE O DINHEIRO EXISTE?' "
        "Clean subtitle below in light cream: 'Simulei uma ilha sem governo, sem banco e sem preços — e deixei o caos se organizar sozinho.' "
        "Small clean footer: 'Juliano Torres  |  Deslize ->'"
    ),
    (
        "slide_02",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (02 / 06 top-right). "
        "Split top-to-bottom visual comparison of two exact graph diagrams. "
        "Top diagram labeled in muted coral 'ESCAMBO DIRETO: 10 TABELAS': 5 glowing coral nodes labeled A, B, C, D, E arranged in a regular pentagon connected by all 10 bilateral lines, with sub-label '10 taxas bilaterais'. "
        "Bottom diagram labeled in bright teal '1 MOEDA CENTRAL: 4 RELAÇÕES': EXACTLY 4 glowing teal outer nodes (A, B, C, D) arranged in a square connected by ONLY 4 straight lines to 1 radiant golden central hub labeled 'MOEDA' in the middle (total 5 nodes, strictly 4 spokes, NO 5th spoke!), with sub-label '4 conexões diretas ao hub'. "
        "Bold headline at top: 'DINHEIRO É COMPRESSÃO DE INFORMAÇÃO' "
        "Short clean caption at bottom: 'Igual a 5 estrangeiros numa sala: em vez de aprender 4 línguas, todos combinam de falar uma só.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_03",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (03 / 06 top-right). "
        "Editorial visual: a dark glowing balance scale transforming from a flat chaotic '1 : 1' mist on the left into crystal-clear golden price bars rising smoothly by scarcity on the right, "
        "with a glowing circular badge showing '99,9%' in crisp gold typography. "
        "Bold headline at top: 'PREÇOS E MOEDA NASCERAM DO ZERO' "
        "Three concise bullet points with teal icons below the illustration: "
        "'• Começando no escuro (troca 1 para 1)' "
        "'• Zero preços programados, zero leiloeiro' "
        "'• 99,9% das trocas convergiram para 1 moeda e 80% zeraram arbitragem' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_04",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (04 / 06 top-right). "
        "Clever editorial illustration: a glowing coral stretchy elastic rubber ruler bending and wobbling chaotically on the left side labeled 'POPULARIDADE: 36/80 caíram na armadilha', "
        "contrasted against a sleek solid golden-teal rigid precision ruler on the right labeled 'COMPRESSÃO MDL: 20/80 + maior consumo real'. "
        "Bold headline at top: 'O TESTE DA RÉGUA DE BORRACHA' "
        "Clean subtitle: 'Um bem super abundante, porém volátil, engana quem só segue a modinha — mas não engana quem busca previsibilidade.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_05",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (05 / 06 top-right). "
        "Editorial multicomputational visual: a luminous branching hypergraph tree of possible futures splitting outward in teal and gold, with a magnifying glass / blind-control filter separating signal from pruning artifact. "
        "Clean large callout metric: '77% – 98%' in warm coral with label 'era só efeito de podar caminhos no teste cego'. "
        "Bold headline at top: 'A LIÇÃO DE HONESTIDADE CIENTÍFICA' "
        "Clean bottom text: 'No motor de grafos do Wolfram, o sinal extra aparece em K=4, mas some em K=6 — mesmo com o ganho econômico crescendo. Ciência real publica onde a métrica falha.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_06",
        f"{STYLE_BIBLE} Vertical 4:5 closing CTA slide (06 / 06 top-right). "
        "Minimalist radiant golden compass and glowing star network centered on deep navy background, elegant scientific aesthetic. "
        "Bold headline in white and gold: 'USAMOS DINHEIRO PORQUE NOSSA MENTE É FINITA' "
        "Subtitle in crisp cream: 'Precisamos de uma régua estável para navegar um mundo complexo.' "
        "Clean dark-glass card in the lower section showing: "
        "'Código aberto • Pacote Wolfram (.wl) • 3 Papers PDF • 31 Testes' "
        "and prominent teal URL: 'github.com/julianotowers/computational-numeraire' "
        "Small footer: 'Juliano Torres  |  julianotorres2025@gmail.com'"
    ),
]

SLIDES_EN = [
    (
        "slide_01",
        f"{STYLE_BIBLE} Vertical 4:5 LinkedIn carousel cover slide (01 / 06 top-right in small muted text). "
        "Central editorial illustration: a serene minimalist stylized island viewed from above surrounded by dark ocean lines, "
        "with 5 distinct minimalist icons arranged in a pentagon connected by tangled glowing dotted arrows showing blocked barter: "
        "a fish, a loaf of bread, an iron anvil, a wooden log, and woven cloth. No coins anywhere. "
        "Bold crisp headline at top in white and gold: 'WHY DOES MONEY EXIST?' "
        "Clean subtitle below in light cream: 'I simulated an island with no government, no bank, and no prices — and let chaos organize itself.' "
        "Small clean footer: 'Juliano Torres  |  Swipe ->'"
    ),
    (
        "slide_02",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (02 / 06 top-right). "
        "Split top-to-bottom visual comparison of two clean network diagrams. "
        "Top diagram labeled in muted coral 'DIRECT BARTER: 10 PRICE TABLES': 5 glowing nodes connected by a tangled dense web of 10 crisscrossing lines. "
        "Bottom diagram labeled in bright teal '1 CENTRAL CURRENCY: 4 LINKS': the same 5 nodes arranged cleanly around one radiant golden hub in the center (like a hub airport), only 4 clean lines. "
        "Bold headline at top: 'MONEY IS DATA COMPRESSION' "
        "Short clean caption at bottom: 'Like 5 strangers from 5 countries in one room: instead of learning 4 languages, everyone speaks one.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_03",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (03 / 06 top-right). "
        "Editorial visual: a dark glowing balance scale transforming from a flat chaotic '1 : 1' mist on the left into crystal-clear golden price bars rising smoothly by scarcity on the right, "
        "with a glowing circular badge showing '99.9%' in crisp gold typography. "
        "Bold headline at top: 'MONEY & PRICES EMERGED FROM SCRATCH' "
        "Three concise bullet points with teal icons below the illustration: "
        "'• Started blind with 1-for-1 trades' "
        "'• Zero programmed prices, zero auctioneer' "
        "'• 99.9% converged to 1 star currency & 80% eliminated arbitrage' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_04",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (04 / 06 top-right). "
        "Clever editorial illustration: a glowing coral stretchy elastic rubber ruler bending and wobbling chaotically on the left side labeled 'POPULARITY: 36/80 fell for the trap', "
        "contrasted against a sleek solid golden-teal rigid precision ruler on the right labeled 'MDL COMPRESSION: 20/80 + higher real consumption'. "
        "Bold headline at top: 'THE RUBBER RULER TEST' "
        "Clean subtitle: 'An abundant yet volatile good fools crowd-followers — but fails minds optimizing for predictability.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_05",
        f"{STYLE_BIBLE} Vertical 4:5 infographic slide (05 / 06 top-right). "
        "Editorial multicomputational visual: a luminous branching hypergraph tree of possible futures splitting outward in teal and gold, with a magnifying glass / blind-control filter separating signal from pruning artifact. "
        "Clean large callout metric: '77% – 98%' in warm coral with label 'was plain path-pruning under a blind null control'. "
        "Bold headline at top: 'A LESSON IN SCIENTIFIC HONESTY' "
        "Clean bottom text: 'In Wolfram hypergraph runs, extra graph shrinkage shows up at K=4 but gets drowned out at K=6 — even as money\\'s economic gain grows. Real science publishes its limits.' "
        "Small footer: 'Juliano Torres'"
    ),
    (
        "slide_06",
        f"{STYLE_BIBLE} Vertical 4:5 closing CTA slide (06 / 06 top-right). "
        "Minimalist radiant golden compass and glowing star network centered on deep navy background, elegant scientific aesthetic. "
        "Bold headline in white and gold: 'WE USE MONEY BECAUSE OUR MINDS ARE FINITE' "
        "Subtitle in crisp cream: 'We need a steady ruler to navigate a complex world.' "
        "Clean dark-glass card in the lower section showing: "
        "'Open Code • Wolfram (.wl) Rules • 3 PDF Papers • 31 Tests' "
        "and prominent teal URL: 'github.com/julianotowers/computational-numeraire' "
        "Small footer: 'Juliano Torres  |  julianotorres2025@gmail.com'"
    ),
]


def generate_one_image(prompt: str, out_path: Path, aspect_ratio: str = "4:5", image_size: str = "2K") -> Path:
    api_key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "aspectRatio": aspect_ratio,
                "imageSize": image_size,
            },
        },
    }
    body = json.dumps(payload).encode("utf-8")

    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        img_bytes = base64.b64decode(inline["data"])
                        out_path.write_bytes(img_bytes)
                        return out_path
            raise RuntimeError(f"No image data returned for {out_path.name}: {str(data)[:300]}")
        except Exception as exc:
            last_err = exc
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"Failed generating {out_path.name}: {last_err}")


def build_pdf_from_pngs(png_paths: list[Path], pdf_path: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in png_paths]
    first, rest = imgs[0], imgs[1:]
    first.save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=rest)
    for im in imgs:
        im.close()


def main() -> None:
    (SOCIAL_DIR / "pt").mkdir(parents=True, exist_ok=True)
    (SOCIAL_DIR / "en").mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, Path]] = []
    for stem, prompt in SLIDES_PT:
        tasks.append((prompt, SOCIAL_DIR / "pt" / f"{stem}.png"))
    for stem, prompt in SLIDES_EN:
        tasks.append((prompt, SOCIAL_DIR / "en" / f"{stem}.png"))

    t0 = time.perf_counter()
    print(f"Generating {len(tasks)} slides with {MODEL} (4:5, 2K)...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(generate_one_image, prompt, out) for prompt, out in tasks]
        for fut in futs:
            p = fut.result()
            print(f"  saved {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} KiB)", flush=True)

    pt_pngs = [SOCIAL_DIR / "pt" / f"slide_0{i}.png" for i in range(1, 7)]
    en_pngs = [SOCIAL_DIR / "en" / f"slide_0{i}.png" for i in range(1, 7)]
    build_pdf_from_pngs(pt_pngs, SOCIAL_DIR / "linkedin-carousel-pt.pdf")
    build_pdf_from_pngs(en_pngs, SOCIAL_DIR / "linkedin-carousel-en.pdf")
    print(f"Built LinkedIn PDFs in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
