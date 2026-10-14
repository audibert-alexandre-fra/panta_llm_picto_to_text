import sys
import re
import json
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams


class ReasoningParser:
    def get_stop_token_ids(self):
        raise NotImplemented

    def from_prompt(self, prompt):
        return self.from_messages([{'role': 'user', 'content': prompt}])

    def from_messages(self, messages, *args, **kwargs):
        raise NotImplemented

    def to_result(self, generated_ids):
        raise NotImplemented

    def get_grammar(self, schema, max_reasoning):
        raise NotImplemented

    @classmethod
    def for_name(cls, name, tokenizer):
        if name == 'chatml': return ChatMLParser(tokenizer)
        elif name == 'think': return ChatTemplateParser(tokenizer, think=True)
        elif name == 'nothink': return ChatTemplateParser(tokenizer, think=False)
        elif name == 'gpt-oss': return GptOssParser(tokenizer)
        elif name == 'gemma4': return Gemma4Parser(tokenizer)
        else: raise NotImplemented("Unsupported parser")

def _schema_ebnf(schema, rule_name='answer_content'):
    import xgrammar
    if schema is None:
        return rule_name + r' ::= ([^\n] | "\n" )*'
    ebnf = str(xgrammar.Grammar.from_json_schema(schema, max_whitespace_cnt=1))
    assert rule_name + " ::=" not in ebnf
    return re.sub(r'(^|\n)\s*root\s*::=', r'\1' + rule_name + ' ::=', ebnf)


class ChatTemplateParser(ReasoningParser):
    """Model-agnostic parser relying on the tokenizer's own chat template.

    think=True: the model reasons inside <think>...</think> before answering
    (Qwen3, DeepSeek-R1-Distill). think=False: no reasoning, the constrained
    answer starts right away (Mistral-Small, Qwen3 with enable_thinking=False).
    """
    SPECIAL = re.compile(r'<\|[^|>]*\|>|<｜[^｜]*｜>|</s>|<s>')

    def __init__(self, tokenizer, think=True):
        self.tokenizer = tokenizer
        self.think = think

    def get_stop_token_ids(self):
        return None

    def from_messages(self, messages, reasoning=None, **kwargs):
        think = self.think and reasoning != 'no'
        try:
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=think)
        except TypeError:
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        # transformers>=5 returns a BatchEncoding instead of a list of ids
        if hasattr(ids, 'keys') and 'input_ids' in ids:
            ids = ids['input_ids']
        return list(ids)

    def to_result(self, generated_ids):
        text = self.tokenizer.decode(list(generated_ids), skip_special_tokens=False)
        if '</think>' in text:
            reasoning, response = text.rsplit('</think>', 1)
        else:
            reasoning, response = '', text
        reasoning = self.SPECIAL.sub('', reasoning.replace('<think>', '')).strip()
        return reasoning, self.SPECIAL.sub('', response).strip()

    def get_grammar(self, schema=None, max_reasoning=None):
        if not self.think:
            return 'root ::= answer_content\n' + _schema_ebnf(schema)
        response_ebnf = r'''
            root ::= reasoning answer
            reasoning ::= reasoning_text "</think>" [ \n]*
            answer ::= answer_content
            reasoning_text ::= ( [^<] | "<" [^/] )*
        '''
        return response_ebnf + '\n' + _schema_ebnf(schema)


class Gemma4Parser(ReasoningParser):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_ids = tokenizer.encode('<turn|>')

    def get_stop_token_ids(self):
        self.eos_token_ids

    def from_messages(self, messages, reasoning=None, **kwargs):
        tokens = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )
        #print(self.tokenizer.decode(tokens))
        return tokens

    def to_result(self, generated_ids):
        boundary = self.tokenizer.encode('<channel|>')[0]
        try:
            reasoning_end = generated_ids.index(boundary)
            #print([self.tokenizer.decode(x) for x in generated_ids[:10]])
            reasoning = self.tokenizer.decode(generated_ids[:reasoning_end], skip_special_tokens=True)
            response = self.tokenizer.decode(generated_ids[reasoning_end + 1:], skip_special_tokens=True)
            return reasoning, response
        except ValueError:
            return '', self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def get_grammar(self, schema=None, max_reasoning = None):
        import xgrammar

        # it is assumed that the tokenizer adds <think> with add_generation_prompt=True
        response_ebnf = r''' 
            root ::= reasoning answer
            reasoning ::= reasoning_text "<channel|>" 
            answer ::= answer_content 
        '''
        if max_reasoning:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^c] ){%d}
        ''' % max_reasoning
        else:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^c] )*
        '''

        if schema is not None:
            schema_ebnf = str(xgrammar.Grammar.from_json_schema(schema, max_whitespace_cnt=1))
            assert "answer_content ::=" not in schema_ebnf
            schema_ebnf = re.sub(r'(^|\n)\s*root\s*::=', r'\1answer_content ::=', schema_ebnf)
        else:
            schema_ebnf = r'answer_content ::= ([^\n] | "\n" )*'

        return response_ebnf + '\n' + schema_ebnf
        

class ChatMLParser(ReasoningParser):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_ids = tokenizer.encode('<|im_end|><|endoftext|>')

    def get_stop_token_ids(self):
        self.eos_token_ids

    def from_messages(self, messages, reasoning=None, **kwargs):
        tokens = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )
        #print(self.tokenizer.decode(tokens))
        return tokens

    def to_result(self, generated_ids):
        boundary = self.tokenizer.encode('</think>')[0]
        try:
            reasoning_end = generated_ids.index(boundary)
            #print([self.tokenizer.decode(x) for x in generated_ids[:10]])
            reasoning = self.tokenizer.decode(generated_ids[:reasoning_end], skip_special_tokens=True)
            response = self.tokenizer.decode(generated_ids[reasoning_end + 1:], skip_special_tokens=True)
            return reasoning, response
        except ValueError:
            return '', self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def get_grammar(self, schema=None, max_reasoning = None):
        import xgrammar

        # it is assumed that the tokenizer adds <think> with add_generation_prompt=True
        response_ebnf = r''' 
            root ::= reasoning answer
            reasoning ::= reasoning_text "</think>" 
            answer ::= answer_content 
        '''
        if max_reasoning:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^/] ){%d}
        ''' % max_reasoning
        else:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^/] )*
        '''

        if schema is not None:
            schema_ebnf = str(xgrammar.Grammar.from_json_schema(schema, max_whitespace_cnt=1))
            assert "answer_content ::=" not in schema_ebnf
            schema_ebnf = re.sub(r'(^|\n)\s*root\s*::=', r'\1answer_content ::=', schema_ebnf)
        else:
            schema_ebnf = r'answer_content ::= ([^\n] | "\n" )*'

        return response_ebnf + '\n' + schema_ebnf
        
class GptOssParser(ReasoningParser):
    def __init__(self, tokenizer):
        import openai_harmony as hy
        self.hy = hy
        self.encoding = hy.load_harmony_encoding(hy.HarmonyEncodingName.HARMONY_GPT_OSS)
        self.encode = self.encoding.encode
        self.decode = self.encoding.decode
        self.effort = {
            'low': self.hy.ReasoningEffort.LOW,
            'medium': self.hy.ReasoningEffort.MEDIUM,
            'high': self.hy.ReasoningEffort.HIGH,
        }
        self.tokenizer = tokenizer

    def get_stop_token_ids(self):
        return self.encoding.stop_tokens_for_assistant_actions()

    def from_messages(self, messages, reasoning='low', current_date="2025-01-01"):
        roles = {
            'system': self.hy.Role.SYSTEM,
            'user': self.hy.Role.USER,
            'developer': self.hy.Role.DEVELOPER,
            'assistant': self.hy.Role.ASSISTANT,
            'tool': self.hy.Role.TOOL,
        }

        convo = self.hy.Conversation.from_messages(
            [
                self.hy.Message.from_role_and_content(self.hy.Role.SYSTEM, self.hy.SystemContent.new().with_reasoning_effort(self.effort[reasoning]).with_conversation_start_date(current_date)),
            ] + [
                self.hy.Message.from_role_and_content(roles[message['role']], message['content']) for message in messages
            ]
        )

        return self.encoding.render_conversation_for_completion(convo, self.hy.Role.ASSISTANT)

    def to_result(self, generated_ids):
        #print([self.tokenizer.decode(x) for x in generated_ids[:10]])
        try:
            entries = self.encoding.parse_messages_from_completion_tokens(generated_ids, self.hy.Role.ASSISTANT, strict=False)
        except self.hy.HarmonyError as e:
            entries = []
        #print(entries)
        response = [x for x in entries if x.channel == 'final']
        reasoning = [x for x in entries if x.channel == 'analysis']
        if len(response) == 0 or '<|channel|>final<|message|>' in response[-1].content[0].text:
            text = self.encoding.decode(generated_ids)
            response = re.sub(r'<\|[^|]+\|>', '', text.split('<|channel|>final<|message|>')[-1])
            #print(f'WARNING: failed to parse gpt-oss output, reverting to heuristic for "{text}" => "{extracted}"', file=sys.stderr)
        else:
            response = response[-1].content[0].text
        reasoning = '' if len(reasoning) == 0 else reasoning[-1].content[0].text
        return reasoning, response

    def get_grammar(self, schema=None, max_reasoning=None):
        import xgrammar

        response_ebnf = r''' 
            root ::= reasoning answer
            reasoning ::= "<|channel|>" "analysis" "<|message|>" reasoning_text "<|end|>" 
            answer ::= "<|start|>" "assistant" "<|channel|>" "final" "<|message|>" answer_content 
        '''
        if max_reasoning:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^|] ){%d}
        ''' % max_reasoning
        else:
            response_ebnf += '''
            reasoning_text ::= ( [^<] | "<" [^|] )*
        '''

        if schema is not None:
            schema_ebnf = str(xgrammar.Grammar.from_json_schema(schema, max_whitespace_cnt=1))
            assert "answer_content ::=" not in schema_ebnf
            schema_ebnf = re.sub(r'(^|\n)\s*root\s*::=', r'\1answer_content ::=', schema_ebnf)
        else:
            schema_ebnf = r'answer_content ::= ([^\n] | "\n" )*'

        return response_ebnf + '\n' + schema_ebnf


class Backend:
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()

    def cleanup(self):
        del self.llm
        import gc
        gc.collect()

    def inference(self, messages, schema=None, reasoning='low'):
        raise NotImplemented

    @classmethod
    def for_name(cls, name, repo_id=None, filename=None, max_length=65536, reasoning_parser='gpt-oss', gpu_memory_utilization=0.95):
        if name == 'vllm': return VllmBackend(repo_id, max_length, reasoning_parser, gpu_memory_utilization=gpu_memory_utilization)
        elif name == 'llama-cpp': return LlamaCppBackend(repo_id, filename, max_length, reasoning_parser)
        elif name == 'transformers': return TransformersBackend(repo_id, max_length, reasoning_parser)
        else: raise NotImplemented("Unsupported backend")


class VllmBackend(Backend):
    def __init__(self, model, max_length, reasoning_parser, gpu_memory_utilization=0.85):
        import os
        os.environ['VLLM_LOGGING_LEVEL'] = 'ERROR'
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        from vllm import LLM
        if os.path.exists(os.path.join(model, 'params.json')) and not os.path.exists(os.path.join(model, 'config.json')):
            # native Mistral checkpoint (consolidated.safetensors + tekken.json)
            self.llm = LLM(model=model, tokenizer_mode='mistral', config_format='mistral', load_format='mistral',
                           max_model_len=max_length, gpu_memory_utilization=gpu_memory_utilization,
                           limit_mm_per_prompt={'image': 0})
        else:
            # VLLM_BATCH_INVARIANT=1 makes greedy decoding independent of batch composition
            # (reproducible runs); it requires an explicit attention backend.
            extra = {'attention_config': {'backend': 'FLASH_ATTN'}} if os.environ.get('VLLM_BATCH_INVARIANT') == '1' else {}
            self.llm = LLM(model=model, load_format=os.environ.get('VLLM_LOAD_FORMAT', 'instanttensor'),
                           max_model_len=max_length, gpu_memory_utilization=gpu_memory_utilization, **extra)
        self.max_length = max_length
        self.tokenizer = self.llm.get_tokenizer()
        self.generated_tokens = 0
        self.parser = ReasoningParser.for_name(reasoning_parser, self.tokenizer)
    
    def inference(self, messages, schema=None, max_reasoning=None, reasoning='low', max_new_tokens=4096, temperature=1.0):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        grammar = self.parser.get_grammar(schema, max_reasoning) if self.parser is not None and reasoning != "no" else None
        #print(grammar)

        sampling = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            stop_token_ids=self.parser.get_stop_token_ids(),
            structured_outputs=StructuredOutputsParams(grammar=grammar) if grammar is not None else None,
        )

        prefill_ids = self.parser.from_messages(messages, reasoning=reasoning)
        #print([self.tokenizer.decode(x) for x in prefill_ids])
        # clip to max tokens
        max_length = self.llm.llm_engine.model_config.max_model_len + max_new_tokens
        if len(prefill_ids) > max_length:
            print(f'WARNING clipping prompt with {len(prefill_ids)} tokens to {max_length}', file=sys.stderr)
            prefill_ids = prefill_ids[-max_length:]

        outputs = self.llm.generate(
            prompts=[{"prompt_token_ids": prefill_ids}],
            sampling_params=sampling,
            use_tqdm=False,
        )
        return self.parser.to_result(outputs[0].outputs[0].token_ids)

    def inference_batch(
            self,
            messages_list: list,
            schema=None,
            max_reasoning=None,
            max_new_tokens: int=4096,
            reasoning: str='low',
            temperature: float=1.0,
        ):
        # Define Grammar; `schema` may be a list with one schema per message
        # (e.g. picto_id restricted to each instance's own candidates).
        if isinstance(schema, list):
            grammars = [self.parser.get_grammar(s, max_reasoning) for s in schema]
        else:
            grammars = [self.parser.get_grammar(schema, max_reasoning) if self.parser is not None else None]
        prefill_batch = []
        # Prepare les messages
        for messages in messages_list:
            prefill_ids = self.parser.from_messages(messages, reasoning=reasoning)
            max_length = self.llm.llm_engine.model_config.max_model_len + max_new_tokens
            if len(prefill_ids) > max_length:
                print(f'WARNING clipping prompt {len(prefill_ids)} -> {max_length}', file=sys.stderr)
                prefill_ids = prefill_ids[-max_length:]
            prefill_batch.append(prefill_ids)

        # Greedy decoding
        sampling = [SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            stop_token_ids=self.parser.get_stop_token_ids(),
            structured_outputs=StructuredOutputsParams(grammar=grammar) if grammar is not None else None,
        ) for grammar in grammars]
        if len(sampling) == 1:
            sampling = sampling[0]
        
        # LLM generate for batching
        outputs = self.llm.generate(
            prompts=[{"prompt_token_ids": p} for p in prefill_batch],
            sampling_params=sampling,
            use_tqdm=False,
        )
        
        self.generated_tokens += sum(len(out.outputs[0].token_ids) for out in outputs)
        #Keep results
        results = [
            self.parser.to_result(out.outputs[0].token_ids)
            for out in outputs
        ]
        return results


class LlamaCppBackend(Backend):
    def __init__(self, repo_id, filename, max_length, reasoning_parser):
        from llama_cpp import Llama
        self.llm = Llama.from_pretrained(
          repo_id=repo_id,
          filename=filename,
          n_ctx=max_length,
          n_gpu_layers=-1,
          verbose=False,
        )
        self.max_length = max_length
        
        from llama_cpp.llama_tokenizer import LlamaHFTokenizer
        self.tokenizer = LlamaHFTokenizer.from_pretrained(repo_id)
        self.parser = ReasoningParser.for_name(reasoning_parser, self.tokenizer)

    def inference(self, messages, schema=None, max_reasoning=None, reasoning='low', max_new_tokens=16384):
        from llama_cpp import LlamaGrammar
        base_prompt_ids = self.parser.from_messages(prompt, reasoning)
        base_prompt = self.parser.decode(base_prompt_ids)
        if schema is not None:
            grammar = self.parser.get_grammar(schema, max_reasoning)
        result = self.llm(
            base_prompt_ids,
            max_tokens=self.max_length,
            grammar=LlamaGrammar.from_string(grammar) if schema else None,
            stop=self.parser.get_stop_token_ids(),
            echo=False
        )
        response = result['choices'][0]['text']
        response_tokens = self.parser.encode(response.replace(base_prompt, ""), allowed_special="all")
        return self.parser.to_result(response_tokens)


class TransformersBackend(Backend):
    def __init__(self, model, max_length, reasoning_parser):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.config = AutoConfig.from_pretrained(model)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        self.max_length = max_length
        self.parser = ReasoningParser.for_name(reasoning_parser, self.tokenizer)

    def get_vocab_size(self):
        return self.config.vocab_size if hasattr(self.config, 'vocab_size') \
            else self.tokenizer.get_vocab_size() if hasattr(self.tokenizer, 'get_vocab_size') \
            else self.tokenizer.vocab_size if hasattr(self.tokenizer, 'vocab_size') \
            else len(self.tokenizer.get_vocab())

    def inference(self, messages, schema=None, max_reasoning=None, reasoning='low', max_new_tokens=16384):
        texts = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer(texts, return_tensors="pt").to(self.llm.device)

        if schema is not None:
            import xgrammar
            grammar = self.parser.get_grammar(schema, max_reasoning)
            tokenizer_info = xgrammar.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.get_vocab_size())
            grammar_compiler = xgrammar.GrammarCompiler(tokenizer_info)
            compiled_grammar = grammar_compiler.compile_grammar(grammar)

            logits_processor = [xgrammar.contrib.hf.LogitsProcessor(compiled_grammar)]
        else:
            logits_processor = []

        generated_ids = self.llm.generate(
            **model_inputs, max_new_tokens=max_new_tokens, logits_processor=logits_processor,
        )

        return self.parser.to_result(generated_ids[0])
        

if __name__ == '__main__':
    prompt = 'How hot is the sun? Give a short answer.'
    #llm = Backend.for_name('llama-cpp', repo_id="unsloth/gpt-oss-20b-GGUF", filename='gpt-oss-20b-Q4_K_M.gguf', reasoning_parser='gpt-oss') 
    #llm = Backend.for_name('transformers', 'openai/gpt-oss-20b', reasoning_parser='gpt-oss') 
    llm = Backend.for_name('vllm', 'openai/gpt-oss-20b', reasoning_parser='gpt-oss') 
    #llm = Backend.for_name('vllm', 'Qwen/Qwen3.5-4B', reasoning_parser='chatml') 
    #llm = Backend.for_name('vllm', 'google/gemma-4-26B-A4B-it', reasoning_parser='gemma4') 

    messages = [{'role': 'user', 'content': prompt}]

    with llm:
        reasoning, response = llm.inference(messages)
        print('REASONING:', reasoning)
        print('RESPONSE:', response)

        schema = {
          "type": "object",
          "properties": {
            "answer": {
              "type": "string"
            },
            "confidence": {
              "type": "number",
              "minimum": 0,
              "maximum": 1
            }
          },
          "required": ["answer", "confidence"],
          "additionalProperties": False
        }

        reasoning, response = llm.inference(messages, schema)
        print('REASONING:', reasoning)
        print('RESPONSE:', response)


