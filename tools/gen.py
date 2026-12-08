# SDXL base 1.0 + T2I-Adapter OpenPose + IP-Adapter Plus (lik sa reference). CPU, GitHub Actions.
import json, sys, os, gc, torch
from PIL import Image
from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter, DPMSolverMultistepScheduler
shard, nsh = int(sys.argv[1]), int(sys.argv[2])
job = json.load(open('art/jobs/current.json'))
items = [it for k, it in enumerate(job['items']) if k % nsh == shard]
if not items: sys.exit(0)
torch.set_num_threads(os.cpu_count())
f16 = torch.float16
adapter = T2IAdapter.from_pretrained('TencentARC/t2i-adapter-openpose-sdxl-1.0', torch_dtype=f16, variant='fp16')
pipe = StableDiffusionXLAdapterPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', adapter=adapter,
        torch_dtype=f16, variant='fp16', use_safetensors=True)
pipe.load_ip_adapter('h94/IP-Adapter', subfolder='sdxl_models', weight_name='ip-adapter-plus_sdxl_vit-h.safetensors',
        image_encoder_folder='models/image_encoder')
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
pipe.set_progress_bar_config(disable=True)
# 1) sve tekstualne i slikovne embedinge racunamo unapred (fp32), pa oslobadjamo enkodere
pipe.text_encoder.to(torch.float32); pipe.text_encoder_2.to(torch.float32); pipe.image_encoder.to(torch.float32)
pre = []
with torch.no_grad():
    for it in items:
        pe, npe, ppe, nppe = pipe.encode_prompt(it['prompt'], device='cpu', num_images_per_prompt=1,
                                                do_classifier_free_guidance=True, negative_prompt=it['neg'])
        ref = Image.open(it['ref']).convert('RGB')
        ipe = pipe.prepare_ip_adapter_image_embeds(ip_adapter_image=[ref], ip_adapter_image_embeds=None, device='cpu',
                                                   num_images_per_prompt=1, do_classifier_free_guidance=True)
        pre.append((pe.float(), npe.float(), ppe.float(), nppe.float(), [e.float() for e in ipe]))
pipe.text_encoder = None; pipe.text_encoder_2 = None; pipe.image_encoder = None; gc.collect()
pipe.unet.to(torch.float32); pipe.adapter.to(torch.float32); pipe.vae.to(torch.float32)
os.makedirs('out', exist_ok=True)
for it, (pe, npe, ppe, nppe, ipe) in zip(items, pre):
    pipe.set_ip_adapter_scale(it.get('ip', 0.6))
    pose = Image.open(it['pose']).convert('RGB')
    img = pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=nppe,
               ip_adapter_image_embeds=ipe, image=pose, width=pose.width, height=pose.height,
               num_inference_steps=it.get('steps', 30), guidance_scale=it.get('cfg', 6.0),
               adapter_conditioning_scale=it.get('pose_scale', 0.9), adapter_conditioning_factor=1.0,
               generator=torch.Generator().manual_seed(it['seed'])).images[0]
    img.save(f"out/{it['id']}.png")
    print('done', it['id'], flush=True)
