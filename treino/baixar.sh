#!/bin/bash
# baixa um pacote @fontsource/<id>, guarda só os arquivos latin 400 e 700 normais, apaga o resto
id="$1"; dest="$(cd "${ABC_DADOS:-dados}" && pwd)/fontes"; mkdir -p "$dest"; tmp=$(mktemp -d -p ${TMPDIR:-/tmp})
cd "$tmp" || exit 1
if timeout 120 npm pack "@fontsource/$id" --silent >/dev/null 2>&1; then
  tar -xzf ./*.tgz --wildcards '*-latin-400-normal.woff2' '*-latin-700-normal.woff2' 2>/dev/null
  find . -name '*.woff2' -exec mv {} "$dest/" \;
fi
cd /; rm -rf "$tmp"
