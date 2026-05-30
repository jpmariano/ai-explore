import { pipeline } from "@huggingface/transformers";

const generator = await pipeline("text-generation", "Xenova/gpt2");

const output = await generator("Artificial intelligence is", {
  max_new_tokens: 30,
});

console.log(output);