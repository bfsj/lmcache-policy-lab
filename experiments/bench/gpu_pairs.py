"""Read input token attribution from the vLLM metrics endpoint."""
import re

SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")

def parse_sources(text):
    totals = dict.fromkeys(SOURCES,0)
    for line in text.splitlines():
        if not line.startswith("vllm:prompt_tokens_by_source_total{"):
            continue
        match = re.search(r'source="([^"]+)"',line)
        if match and match[1] in totals:
            totals[match[1]] += int(float(line.rsplit("}",1)[1].strip().split()[0]))
    return totals


async def metrics(session,url):
    async with session.get(url+"/metrics") as response:
        response.raise_for_status()
        return parse_sources(await response.text())
