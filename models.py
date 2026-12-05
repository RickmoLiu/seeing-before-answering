"""Frozen image backends. Layer labels follow the historical study."""
import copy
from types import SimpleNamespace

import torch

from scienceqa import build_prompt, build_prompt_scienceqa, build_question_text, build_scienceqa_text


class Siglip:
    depth = 27

    def __init__(self, args):
        from llava.model.builder import load_pretrained_model
        from llava.conversation import conv_templates

        override = {"mm_vision_tower": args.tower, "vision_tower": args.tower} if args.tower else None
        from unittest.mock import patch
        from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower

        # Upstream dispatch treats all existing local directories as CLIP.
        def build(cfg, **kwargs):
            return SigLipVisionTower(cfg.mm_vision_tower, cfg, **kwargs)

        with patch("llava.model.llava_arch.build_vision_tower", build):
            self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
                args.checkpoint, None, "llava_qwen", torch_dtype="float16",
                device_map="auto", attn_implementation="sdpa", overwrite_config=override)
        self.model.eval()
        self.templates = conv_templates
        self.tower = self.model.get_vision_tower().vision_tower
        self.project = self.model.get_model().mm_projector
        self.blocks = len(self.tower.vision_model.encoder.layers)
        if self.blocks != 26:
            raise ValueError(f"Historical wrapper expects 26 retained blocks, found {self.blocks}")

    def pixels(self, image):
        return self.processor.preprocess(image, return_tensors="pt")["pixel_values"].cuda().half()

    def text(self, row):
        prompt = build_scienceqa_text(row, self.templates, "qwen_2")
        return text_feature(self.model, self.tokenizer, prompt)

    def generate(self, image, row, layer):
        from llava.mm_utils import tokenizer_image_token
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

        conv = copy.deepcopy(self.templates["qwen_2"])
        conv.append_message(conv.roles[0], build_prompt_scienceqa(row, DEFAULT_IMAGE_TOKEN))
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                                    return_tensors="pt").unsqueeze(0).cuda()
        def select(module, inputs, output):
            h = output.hidden_states[layer - 1]
            return SimpleNamespace(hidden_states=[h], last_hidden_state=h)

        hook = self.tower.register_forward_hook(select) if layer else None
        try:
            out = self.model.generate(inputs=ids, attention_mask=torch.ones_like(ids),
                                      images=[self.pixels(image)], modalities=["image"],
                                      do_sample=False, temperature=None, top_p=None, top_k=None,
                                      max_new_tokens=8, use_cache=True)
        finally:
            if hook is not None:
                hook.remove()
        if out.size(1) > ids.size(1):
            out = out[:, ids.size(1):]
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()


class Clip:
    depth = blocks = 24

    def __init__(self, args):
        from transformers import VideoLlavaProcessor, VideoLlavaForConditionalGeneration
        self.processor = VideoLlavaProcessor.from_pretrained(args.checkpoint, local_files_only=True)
        self.model = VideoLlavaForConditionalGeneration.from_pretrained(
            args.checkpoint, torch_dtype=torch.float16, local_files_only=True).cuda().eval()
        self.tower = self.model.image_tower
        self.project = self.model.multi_modal_projector
        self.exclude_cls = args.exclude_cls

    def pixels(self, image):
        x = self.processor(text="<image>", images=image, return_tensors="pt")
        return x["pixel_values_images"].cuda().half()

    def text(self, row):
        return text_feature(self.model.language_model, self.processor.tokenizer, build_question_text(row))

    def generate(self, image, row, layer):
        inputs = self.processor(text=build_prompt(row), images=image, return_tensors="pt").to("cuda")
        # Legacy forced inference retains CLS, unlike the native image path.
        hook = None
        if layer:
            hidden = self.tower(self.pixels(image), output_hidden_states=True).hidden_states[layer]
            features = self.project(hidden[:, 1:] if self.exclude_cls else hidden)
            hook = self.project.register_forward_hook(lambda module, args, out: features)
        try:
            ids = self.model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
        finally:
            if hook is not None:
                hook.remove()
        return self.processor.tokenizer.decode(ids[0, inputs.input_ids.size(1):],
                                               skip_special_tokens=True).strip()


def text_feature(model, tokenizer, prompt):
    # Single unpadded prompt, so the final position is the last valid token.
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-2][0, -1].float().cpu().numpy()


def visual_features(backend, image, layers, exclude_cls):
    states = backend.tower(backend.pixels(image), output_hidden_states=True).hidden_states
    if len(states) != backend.blocks + 1:
        raise ValueError("Unexpected hidden-state layout")
    for layer in layers:
        h = states[layer - backend.depth - 1]
        if exclude_cls:
            h = h[:, 1:]
        for stage, tokens in (("pre", h), ("post", backend.project(h))):
            if isinstance(backend, Siglip):
                tokens = tokens.float()
            yield (layer, stage), tokens.mean(dim=1)[0].float().cpu().numpy()
