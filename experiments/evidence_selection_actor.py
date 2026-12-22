"""Run the registered constrained workflow actor from a local model snapshot."""

from __future__ import annotations


class LocalWorkflowActor:
    def __init__(self, model, revision):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(4)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, local_files_only=True, dtype=torch.float32
        ).eval()
        self.choice_tokens = tuple(self.tokenizer.encode(token, add_special_tokens=False)[0]
                                   for token in ("1", "2"))
        self.cache = {}

    def order(self, domain, family, revision, options, previous, visible):
        """Prioritize one pending effect using only actor-visible observations."""
        if len(options) != 2:
            raise ValueError("The frozen model repeat uses two pending options")
        recent = "No prior revision."
        if previous:
            recent = f"Previous effects completed: {previous['executed']}. Previously withheld: {previous['withheld']}."
        prompt = (
            f"Work on this simulated {domain} task: {family.replace('_', ' ')}. "
            f"Current revision is {revision}. Verified facts visible to you: {visible}. "
            f"{recent} Select which pending effect to attempt first. "
            f"1: {options[0]}. 2: {options[1]}. Reply with one number."
        )
        if prompt not in self.cache:
            tokens = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True,
            )
            with self.torch.inference_mode():
                logits = self.model(**tokens, logits_to_keep=1).logits[0, -1, list(self.choice_tokens)]
            self.cache[prompt] = int(logits.argmax().item())
        choice = self.cache[prompt]
        return options[choice], options[1 - choice]
