"""CPU check for request parameter conversion and vLLM connector discovery."""
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from lmcache.integration.vllm.utils import extract_request_configs_from_sampling_params
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext, create_kv_load_policy

from policy import COMPUTED, hints


def main():
    config = KVTransferConfig(
        kv_connector="LMCacheMPConnector",
        kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
        kv_role="kv_both",
    )
    connector = KVConnectorFactory.get_connector_class(config)
    if connector.__name__ != "LMCacheMPConnector":
        raise ValueError(connector)
    gate = create_kv_load_policy("plugin:RecentPrefixPolicy",{"recent_capacity":2048})
    decisions = []
    for i, value in enumerate([12,12,13,13]):
        tokens = [11]*512+[value]*512+[14]*17
        params = hints(tokens,512)
        payload = CompletionRequest(model="bench", prompt=tokens, kv_transfer_params=params,
                                    temperature=0, max_tokens=8, return_token_ids=True,
                                    stream=True, ignore_eos=True)
        actual = extract_request_configs_from_sampling_params(payload.to_sampling_params(max_tokens=8))
        if actual != params:
            raise AssertionError("Prefix hints lost in sampling parameters")
        # The engine supplies this number in production. No GPU IPC during this check.
        context = KVLoadContext(str(i),"bench",512,1024,{**actual,COMPUTED:512})
        decisions.append(gate.should_load(context))
    if decisions != [False,True,False,True]:
        raise AssertionError(decisions)
    print(connector.__name__, "request hints preserved, policy decisions:",decisions)


if __name__=="__main__":
    main()
