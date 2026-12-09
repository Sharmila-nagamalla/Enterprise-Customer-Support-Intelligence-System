
import json
import re

from src.config import (
    LLM_MODEL_ID,
    ADAPTER_PATH,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P
)

from src.prompts.templates import build_prompt


class Generator:

    def __init__(self):

        self.pipe = None

        if LLM_MODEL_ID:
            self.load_model()

    def load_model(self):

        try:

            import torch

            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                pipeline
            )

            tokenizer = AutoTokenizer.from_pretrained(
                LLM_MODEL_ID,
                trust_remote_code=True
            )

            kwargs = {
                "trust_remote_code": True
            }

            if torch.cuda.is_available():

                kwargs.update({
                    "device_map": "auto",
                    "torch_dtype": torch.float16
                })

            else:

                kwargs["torch_dtype"] = torch.float32

            model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL_ID,
                **kwargs
            )

            if ADAPTER_PATH:

                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model,
                    ADAPTER_PATH
                )

            self.pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer
            )

        except Exception as exc:

            print(
                "LLM loading failed. Using fallback.",
                exc
            )

    @staticmethod
    def fallback(question, documents):

        q = question.lower()

        intent = "general_support"
        priority = "medium"

        if any(
            word in q
            for word in [
                "payment", "charged",
                "deducted", "transaction"
            ]
        ):
            intent = "payment_order_status"
            priority = "high"

        elif any(
            word in q
            for word in ["refund", "returned"]
        ):
            intent = "refund_status"

        elif any(
            word in q
            for word in [
                "delivery", "package",
                "tracking", "late"
            ]
        ):
            intent = "delivery_delay"

        elif any(
            word in q
            for word in ["damaged", "broken"]
        ):
            intent = "damaged_item"
            priority = "high"

        elif any(
            word in q
            for word in ["login", "password", "account"]
        ):
            intent = "account_login"

        elif any(
            word in q
            for word in ["subscription", "cancel"]
        ):
            intent = "subscription_cancel"

        excerpts = [
            item["text"].replace("\n", " ")
            for item in documents[:2]
        ]

        response = " ".join(excerpts)

        if not response:
            response = (
                "I could not find an applicable policy document."
            )

        response += (
            " I cannot verify your individual account "
            "or transaction status from policy documents. "
            "Please contact support for verification."
        )

        return {
            "intent": intent,
            "priority": priority,
            "response": response,
            "escalation_required": True,
            "escalation_reason": (
                "Customer-specific status requires "
                "verification by an authorized system."
            ),
            "sources": list(dict.fromkeys(
                item["source"] for item in documents
            ))
        }

    @staticmethod
    def parse_json(output):

        output = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            output.strip(),
            flags=re.I
        )

        start = output.find("{")
        end = output.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "Model did not return a JSON object"
            )

        result = json.loads(
            output[start:end + 1]
        )

        required = {
            "intent",
            "priority",
            "response",
            "escalation_required",
            "escalation_reason",
            "sources"
        }

        if not required.issubset(result):
            raise ValueError(
                "Missing required JSON fields"
            )

        if result["priority"] not in {
            "low", "medium", "high"
        }:
            result["priority"] = "medium"

        if not isinstance(result["sources"], list):
            result["sources"] = []

        result["escalation_required"] = bool(
            result["escalation_required"]
        )

        return result

    def answer(
        self,
        question,
        documents,
        few_shot=False
    ):

        if self.pipe is None:
            return self.fallback(
                question,
                documents
            )

        context = "\n\n".join(
            f"[Source: {item['source']}]\n{item['text']}"
            for item in documents
        )

        prompt = build_prompt(
            question,
            context or "No policy context retrieved.",
            few_shot
        )

        try:

            generated = self.pipe(
                prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=TEMPERATURE > 0,
                temperature=max(TEMPERATURE, 0.01),
                top_p=TOP_P,
                return_full_text=False
            )[0]["generated_text"]

            result = self.parse_json(generated)

            allowed_sources = {
                item["source"]
                for item in documents
            }

            result["sources"] = [
                source
                for source in result["sources"]
                if source in allowed_sources
            ]

            return result

        except Exception as exc:

            result = self.fallback(
                question,
                documents
            )

            result["validation_warning"] = str(exc)

            return result
