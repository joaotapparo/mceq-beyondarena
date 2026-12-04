"""Baixa os dados brutos do BeyondArena e confere a integridade de cada arquivo.

Uso (na raiz do repositório):
    .venv/bin/python scripts/baixar_dados.py

O que baixa (nada é editado depois de baixado):
1. Os resultados por split dos 8 modelos com HPO no BeyondArena (`hpo_results.parquet`), publicados
   pelos autores no servidor data.tabarena.ai (só os arquivos abrem; o servidor não tem página nem lista pastas; URLs completas em URL_RESULTADOS). São os mesmos arquivos que o pacote `tabarena` baixa.
2. Os metadados das tarefas (`BeyondArena_tasks_metadata.csv`), versionados no repositório
   autogluon/tabarena, fixados em um commit.

Integridade: o MD5 de cada parquet é comparado com o publicado pelos próprios autores em
`packages/tabarena/src/tabarena/models/_artifacts/results_checksums.json` (mesmo commit). O MD5 do CSV
de metadados foi registrado por nós no acesso de 25/11/2026. Se algum arquivo mudar na fonte, o script
para com erro em vez de seguir com dados diferentes.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "dados" / "brutos"

COMMIT = "c2661e3edee6bbd0f4cc1ad7d922501afa05231b"  # autogluon/tabarena, acesso em 25/11/2026
URL_RESULTADOS = "https://data.tabarena.ai/cache/artifacts/beyond_iid_benchmark_2026/methods/{modelo}/results/hpo_results.parquet"
URL_METADADOS = (f"https://raw.githubusercontent.com/autogluon/tabarena/{COMMIT}/packages/tabarena/src/"
                 "tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv")

# MD5 publicados pelos autores (results_checksums.json no commit acima)
MD5_RESULTADOS = {
    "CatBoost": "fad99cd07f599af37b03fc299c4c0b28",
    "ExtraTrees": "0307ff61c34954d7ca311ace59bdeb1c",
    "LightGBM": "c1243f6b60c59d2b40a29c4d184874f4",
    "LinearModel": "8ce04b4657af5d01ab6d0d48874de4e6",
    "RandomForest": "acfef5b9a4644036938503baae016372",
    "TA-RealMLP": "130e359bd1422d249f6cf9ae09086efd",
    "TA-TabM": "02d6f837498d7decf7ab0757454ade36",
    "XGBoost": "ba4d891995bd6e9ac490c5f208a1850e",
}
MD5_METADADOS = "4150582124f006bf36fb3c8d91ae7765"


def md5(caminho: Path) -> str:
    return hashlib.md5(caminho.read_bytes()).hexdigest()


def baixa(url: str, caminho: Path, md5_esperado: str) -> None:
    if caminho.exists() and md5(caminho) == md5_esperado:
        print(f"já existe, MD5 ok: {caminho.relative_to(RAIZ)}")
        return
    print(f"baixando {url}")
    # o servidor (Cloudflare) recusa o User-Agent padrão do urllib; usamos um nome genérico
    pedido = urllib.request.Request(url, headers={"User-Agent": "python-download-script/1.0"})
    with urllib.request.urlopen(pedido, timeout=120) as resposta:
        caminho.write_bytes(resposta.read())
    obtido = md5(caminho)
    if obtido != md5_esperado:
        caminho.unlink()
        sys.exit(f"ERRO: MD5 de {caminho.name} é {obtido}, esperado {md5_esperado}. A fonte mudou; arquivo removido.")
    print(f"ok: {caminho.relative_to(RAIZ)} ({caminho.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    (DESTINO / "resultados").mkdir(parents=True, exist_ok=True)
    for modelo, esperado in MD5_RESULTADOS.items():
        baixa(URL_RESULTADOS.format(modelo=modelo), DESTINO / "resultados" / f"{modelo}.parquet", esperado)
    baixa(URL_METADADOS, DESTINO / "BeyondArena_tasks_metadata.csv", MD5_METADADOS)


if __name__ == "__main__":
    main()
