import argparse
import json
import os
import random
import re

import evaluate
import torch
try:  # vendored patch: vLLM optional (HF-generate path); only used under --use_vllm
    import vllm
except ImportError:
    vllm = None

from eval.gsm.examplars import EXAMPLARS as GSM_EXAMPLARS
from eval.utils import (
    check_and_upload_model_metadata,
    dynamic_import_function,
    generate_completions,
    load_hf_lm,
    load_hf_tokenizer,
    query_openai_chat_model,
    upload_results_to_hf,
)

exact_match = evaluate.load("exact_match")


def main(args):
    random.seed(42)

    print("Loading data...")
    test_data = []
    with open(os.path.join(args.data_dir, "test.jsonl")) as fin:
        for line in fin:
            example = json.loads(line)
            test_data.append({
                "question": example["question"],
                "answer": example["answer"].split("####")[1].strip()
            })

    # some numbers are in the `x,xxx` format, and we want to remove the comma
    for example in test_data:
        example["answer"] = re.sub(r"(\d),(\d)", r"\1\2", example["answer"])
        assert float(example["answer"]), f"answer is not a valid number: {example['answer']}"

    if args.max_num_examples and len(test_data) > args.max_num_examples:
        test_data = random.sample(test_data, args.max_num_examples)


    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir, exist_ok=True)

    global GSM_EXAMPLARS
    if args.n_shot:
        if len(GSM_EXAMPLARS) > args.n_shot:
            GSM_EXAMPLARS = random.sample(GSM_EXAMPLARS, args.n_shot)
        demonstrations = []
        for example in GSM_EXAMPLARS:
            if args.no_cot:
                demonstrations.append(
                    "Quesion: " + example["question"] + "\n" + "Answer: " + example["short_answer"]
                )
            else:
                demonstrations.append(
                    "Question: " + example["question"] + "\n" + "Answer: " + example["cot_answer"]
                )
        prompt_prefix = "Answer the following questions.\n\n" + "\n\n".join(demonstrations) + "\n\n"
    else:
        prompt_prefix = "Answer the following question.\n\n"

    if args.use_chat_format:
        chat_formatting_function = dynamic_import_function(args.chat_formatting_function)
        def apply_chat_format(example, tokenizer):
            messages = [{"role": "user", "content": prompt_prefix + "Question: " + example["question"].strip()}]
            prompt = chat_formatting_function(messages, tokenizer, add_bos=False)
            prompt += "Answer:" if prompt[-1] in ["\n", " "] else " Answer:"
            return prompt

    if args.model_name_or_path:
        print("Loading model and tokenizer...")
        tokenizer = load_hf_tokenizer(
            model_name_or_path=args.model_name_or_path,
            revision=args.hf_revision,
            tokenizer_name_or_path=args.tokenizer_name_or_path,
            use_fast_tokenizer=not args.use_slow_tokenizer,
        )
        if args.use_vllm:
            # Local patch (2026-09-04): make vLLM gpu_memory_utilization / max_model_len
            # settable from the environment (mirrors eval/bbh/run_eval.py). vLLM claims 90%
            # of the visible card by default; this box is shared, so it must be capped. Both
            # knobs default to None -> upstream behaviour when unset. Reached only under
            # --use_vllm, which no HF-path task passes, so inert for every existing run.
            _vllm_kwargs = {}
            _mem = os.environ.get("VLLM_GPU_MEM_UTIL")
            if _mem:
                _vllm_kwargs["gpu_memory_utilization"] = float(_mem)
            _mlen = os.environ.get("VLLM_MAX_MODEL_LEN")
            if _mlen:
                _vllm_kwargs["max_model_len"] = int(_mlen)
            model = vllm.LLM(
                model=args.model_name_or_path,
                tokenizer=args.tokenizer_name_or_path if args.tokenizer_name_or_path else args.model_name_or_path,
                tokenizer_mode="slow" if args.use_slow_tokenizer else "auto",
                tensor_parallel_size=torch.cuda.device_count(),
                tokenizer_revision=args.hf_revision,
                revision=args.hf_revision,
                **_vllm_kwargs,
            )
            stop_strings = args.additional_stop_sequence
            # we only use stop token for non-chat format (usually applied to vanilla pretrained language models).
            # For chat format, we will rely on the model knows when to stop.
            if not args.use_chat_format:
                stop_strings += ["\n\n"] if args.stop_at_double_newline else ["\n"]
            sampling_params = vllm.SamplingParams(
                temperature=0,
                max_tokens=512,
                stop=stop_strings
            )
            if args.use_chat_format:
                prompts = [apply_chat_format(example, tokenizer) for example in test_data]
            else:
                prompts = [prompt_prefix + "Question: " + example["question"].strip() + "\nAnswer:" for example in test_data]
            # We need to remap the outputs to the prompts because vllm might not return outputs for some prompts (e.g., if the prompt is too long)
            generations = model.generate(prompts, sampling_params)
            prompt_to_output = {
                g.prompt: g.outputs[0].text for g in generations
            }
            outputs = [prompt_to_output[prompt] if prompt in prompt_to_output else "" for prompt in prompts]
        else:
            model = load_hf_lm(
                model_name_or_path=args.model_name_or_path,
                revision=args.hf_revision,
                load_in_8bit=args.load_in_8bit,
                device_map="balanced_low_0" if torch.cuda.device_count() > 1 else "auto",
                gptq_model=args.gptq,
            )
            from transformers import GPTNeoXForCausalLM, OPTForCausalLM
            if isinstance(model, GPTNeoXForCausalLM) or isinstance(model, OPTForCausalLM):
                tokenizer.model_max_length = model.config.max_position_embeddings
                print("Set tokenizer.model_max_length to model.config.max_position_embeddings: {}".format(model.config.max_position_embeddings))
            if args.use_chat_format:
                prompts = [apply_chat_format(example, tokenizer) for example in test_data]
            else:
                prompts = [prompt_prefix + "Question: " + example["question"].strip() + "\nAnswer:" for example in test_data]
            new_line_token = tokenizer.encode("\n", add_special_tokens=False)[-1] # get the last token because the tokenizer may add space tokens at the start.
            stop_tokens = [[new_line_token]]
            stop_tokens += [[tokenizer.encode(stop_seq, add_special_tokens=False)[-1]] for stop_seq in args.additional_stop_sequence]
            if args.stop_at_double_newline:
                # We'll stop generation at double new line (check if that's 1 or 2 tokens)
                double_new_line_token = tokenizer.encode("\n\n", add_special_tokens=False)[-1]
                if new_line_token == double_new_line_token:
                    stop_tokens = [new_line_token, new_line_token]   # double new line is two new line tokens
                else:
                    stop_tokens = [double_new_line_token]  # double new line has its own token
            outputs = generate_completions(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                # Local patch (2026-09-01): 512 -> 192. Under --use_chat_format the
                # stop_id_sequences below are disabled ("rely on the model knows
                # when to stop"), which OLMo-2-1B-base does not — 97.3% of the 1319
                # outputs ran to the full 512 while the answer had already appeared
                # at median token 57 (p95 123; the latest CORRECT answer of 450 was
                # at 169). Measured on the iter_000 predictions: a 192 cap keeps
                # 450/450 correct answers, i.e. exact_match is unchanged at 0.3450,
                # for 0.37x the wall clock (21 min -> ~8 min). 128 would drop 7
                # answers (0.3396); 64 is catastrophic (0.2208). Headroom over the
                # observed worst case is only 23 tokens — if a finetuned model
                # starts producing longer chains, raise this before trusting a
                # GSM8K regression. NOT applied to eval/bbh (its answers land at
                # median 111, max 436 — a 192 cap there costs -0.070).
                max_new_tokens=192,
                batch_size=args.eval_batch_size,
                stop_id_sequences=[stop_tokens] if not args.use_chat_format else None,  # we only use stop token for non-chat format (usually applied to vanilla pretrained language models). For chat format, we will rely on the model knows when to stop.
                do_sample=False,
            )
    else:
        instances = [{"id": prompt, "prompt": prompt} for _, prompt in enumerate(prompts)]
        results = query_openai_chat_model(
            engine=args.openai_engine,
            instances=instances,
            batch_size=args.eval_batch_size if args.eval_batch_size else 10,
            output_path=os.path.join(args.save_dir, "openai_results.jsonl"),
        )
        outputs = [result["output"] for result in results]

    predictions = []
    for output in outputs:
        # vendored patch: in chat format this eval disables stop sequences and
        # relies on the model emitting EOS. A base / weakly chat-tuned model may
        # not, instead running on with fabricated follow-on turns until the token
        # cap — so "last number" extraction would grab a number from the runaway
        # tail. Cut at the first turn / next-question marker so we extract only
        # the model's actual first-turn answer. (Self-stopping models are
        # unaffected: no marker is present.)
        answer_text = output
        cut = len(answer_text)
        for _m in ("<|user|>", "<|assistant|>", "<|system|>", "\n\nQuestion:", "\nQuestion:"):
            _i = answer_text.find(_m)
            if _i != -1:
                cut = min(cut, _i)
        answer_text = answer_text[:cut]
        # replace numbers like `x,xxx` with `xxxx`
        answer_text = re.sub(r"(\d),(\d)", r"\1\2", answer_text)
        numbers = re.findall(r"[-+]?\d*\.\d+|\d+", answer_text)
        if numbers:
            predictions.append(numbers[-1])
        else:
            predictions.append(answer_text)

    print("Calculating accuracy...")
    targets = [example["answer"] for example in test_data]

    em_score = exact_match.compute(predictions=predictions, references=targets, ignore_case=True, ignore_punctuation=True)["exact_match"]
    print(f"Exact match : {em_score}")

    predictions = [{
        "question": example["question"],
        "answer": example["answer"],
        "model_output": output,
        "prediction": pred
    } for example, output, pred in zip(test_data, outputs, predictions)]

    with open(os.path.join(args.save_dir, "predictions.jsonl"), "w") as fout:
        for prediction in predictions:
            fout.write(json.dumps(prediction) + "\n")

    with open(os.path.join(args.save_dir, "metrics.json"), "w") as fout:
        json.dump({
            "exact_match": em_score
        }, fout, indent=4)

    if args.upload_to_hf is not None:
        # upload metrics to HF. Main metric is the accuracy
        results = { "exact_match": em_score }
        task_name = "oi_gsm8k_cot"
        primary_score = results["exact_match"]
        upload_results_to_hf(
            results,
            args.upload_to_hf,
            args.hf_upload_name,
            task_name=task_name,
            primary_score=primary_score,
            prepend_timestamp=True,
        )
        check_and_upload_model_metadata(
            args.model_name_or_path, args.upload_to_hf, args.hf_upload_name, hf_revision=args.hf_revision
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/gsm"
    )
    parser.add_argument(
        "--max_num_examples",
        type=int,
        default=None,
        help="maximum number of examples to evaluate."
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="results/gsm"
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="if specified, we will load the model to generate the predictions."
    )
    parser.add_argument(
        "--hf_revision",
        type=str,
        default=None,
        help="if specified, we will load the model from a revision of the model in the hub"
    )
    parser.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        default=None,
        help="if specified, we will load the tokenizer from here."
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If given, we will use the slow tokenizer."
    )
    parser.add_argument(
        "--openai_engine",
        type=str,
        default=None, help="if specified, we will use the OpenAI API to generate the predictions."
    )
    parser.add_argument(
        "--n_shot",
        type=int,
        default=8,
        help="max number of examples to use for demonstration."
    )
    parser.add_argument(
        "--no_cot",
        action="store_true",
        help="If given, we're evaluating a model without chain-of-thought."
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="batch size for evaluation."
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="load model in 8bit mode, which will reduce memory and speed up inference."
    )
    parser.add_argument(
        "--gptq",
        action="store_true",
        help="If given, we're evaluating a 4-bit quantized GPTQ model."
    )
    parser.add_argument(
        "--use_vllm",
        action="store_true",
        help="If given, we will use the vllm library, which will likely increase the inference throughput."
    )
    parser.add_argument(
        "--use_chat_format",
        action="store_true",
        help="If given, we will use the chat format for the prompts."
    )
    parser.add_argument(
        "--chat_formatting_function",
        type=str,
        default="eval.templates.create_prompt_with_tulu_chat_format",
        help="The function to use to create the chat format. This function will be dynamically imported. Please see examples in `eval/templates.py`."
    )
    parser.add_argument(
        "--stop_at_double_newline",
        action="store_true",
        help="If given, will stop generation at double newline instead of single."
    )
    parser.add_argument(
        '--additional_stop_sequence',
        type=str,
        nargs="+",
        default=[],
        help="Additional stop sequences to use when generating completions. Useful for e.g. llama-3-instruct."
    )
    parser.add_argument(
        "--upload_to_hf",
        type=str,
        default=None,
        help="If specified, we will upload the results to Hugging Face Datasets. "
             "This should be the name of the dataset to upload to."
    )
    parser.add_argument(
        "--hf_upload_name",
        type=str,
        default=None,
        help="If uploading to hf, this is the model name"
    )
    args = parser.parse_args()

    # model_name_or_path and openai_engine cannot be both None or both not None.
    assert (args.model_name_or_path is None) != (args.openai_engine is None), "Either model_name_or_path or openai_engine should be specified."
    main(args)
