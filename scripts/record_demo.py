"""Automated demo recording & screenshots for the SARB-GMM web system (Playwright + Edge + ffmpeg).

Usage:
  python scripts/record_demo.py --url http://127.0.0.1:5000 --video ..\\DEMO.mp4
Requires: playwright (uses installed Microsoft Edge), imageio-ffmpeg, Pillow.
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import time

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CAPTION_JS = """
() => {
  if (document.getElementById('__cap')) return;
  const d = document.createElement('div');
  d.id = '__cap';
  d.style.cssText = 'position:fixed;left:50%;bottom:26px;transform:translateX(-50%);max-width:1100px;' +
    'background:rgba(18,26,45,0.86);color:#fff;padding:12px 26px;border-radius:14px;font-size:19px;' +
    'font-family:"Microsoft YaHei",sans-serif;letter-spacing:0.3px;z-index:99999;text-align:center;' +
    'box-shadow:0 8px 28px rgba(0,0,0,0.25);opacity:0;transition:opacity .35s ease;pointer-events:none;';
  document.body.appendChild(d);
}
"""


def set_caption(page, text):
    page.evaluate(CAPTION_JS)
    page.evaluate(
        """(t) => {
            const d = document.getElementById('__cap');
            d.style.opacity = '0';
            setTimeout(() => { d.textContent = t; d.style.opacity = '1'; }, 160);
        }""",
        text,
    )
    time.sleep(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--video", default=os.path.join(ROOT, "..", "DEMO.mp4"))
    ap.add_argument("--shot-dir", default=os.path.join(ROOT, "paper", "figures", "screenshots"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.shot_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
    vdir = tempfile.mkdtemp(prefix="sarb_demo_")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 760},
            record_video_dir=None if args.no_video else vdir,
            record_video_size={"width": 1280, "height": 760},
        )
        page = ctx.new_page()
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_function("document.querySelector('#modelStatus').textContent.includes('已加载')", timeout=20000)
        time.sleep(1.0)

        # 1) overview
        set_caption(page, "① 系统首页：已加载 50% 标签训练的 GMM 原型模型（VOC 2007 · 20 类）")
        time.sleep(2.6)

        # 2) choose sample image & predict
        page.locator(".sample-thumb").nth(2).click()
        time.sleep(0.8)
        set_caption(page, "② 选择示例图像，点击「开始识别」进行多标签预测")
        time.sleep(1.6)
        page.click("#predictBtn")
        page.wait_for_selector("#resultPanel:not([hidden])", timeout=20000)
        time.sleep(1.4)
        set_caption(page, "③ 多标签识别结果：检出类别标签 + 20 类置信度分布 + 推理耗时")
        time.sleep(2.8)

        # 3) prototype visualization
        page.click('.tab[data-page="prototypes"]')
        time.sleep(1.2)
        page.select_option("#protoClass", "person")
        time.sleep(0.8)
        set_caption(page, "④ 原型可视化：语义特征 PCA 投影、GMM 协方差椭圆与均值、KMeans 质心对比")
        time.sleep(3.2)

        # 4) results dashboard
        page.click('.tab[data-page="results"]')
        time.sleep(1.4)
        set_caption(page, "⑤ 实验结果：10% / 30% / 50% 标签比例下 mAP 对比与训练收敛曲线")
        time.sleep(3.4)

        # 5) method architecture
        page.click('.tab[data-page="method"]')
        time.sleep(1.2)
        set_caption(page, "⑥ 方法架构：语义解耦 + ILRB 混合分支 + 自适应 GMM 原型 + Partial SupCon")
        time.sleep(3.2)

        page.evaluate("() => { const d = document.getElementById('__cap'); if (d) d.style.opacity = '0'; }")
        time.sleep(0.8)
        video_path = page.video.path() if not args.no_video else None
        ctx.close()
        browser.close()

        # clean screenshots pass (no caption overlay) for the paper
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_function("document.querySelector('#modelStatus').textContent.includes('已加载')", timeout=20000)
        page.locator(".sample-thumb").nth(2).click()
        time.sleep(0.6)
        page.click("#predictBtn")
        page.wait_for_selector("#resultPanel:not([hidden])", timeout=20000)
        time.sleep(1.0)
        page.screenshot(path=os.path.join(args.shot_dir, "ui_recognize.png"), full_page=True)
        page.click('.tab[data-page="prototypes"]')
        time.sleep(1.0)
        page.select_option("#protoClass", "person")
        time.sleep(1.2)
        page.screenshot(path=os.path.join(args.shot_dir, "ui_prototypes.png"), full_page=True)
        page.click('.tab[data-page="results"]')
        time.sleep(1.2)
        page.screenshot(path=os.path.join(args.shot_dir, "ui_results.png"), full_page=True)
        page.click('.tab[data-page="method"]')
        time.sleep(1.0)
        page.screenshot(path=os.path.join(args.shot_dir, "ui_method.png"), full_page=True)
        browser.close()

    # stitch fig5 (recognize + prototypes side by side)
    try:
        a = Image.open(os.path.join(args.shot_dir, "ui_recognize.png")).convert("RGB")
        b = Image.open(os.path.join(args.shot_dir, "ui_prototypes.png")).convert("RGB")
        w = 1180
        a = a.resize((w, int(a.height * w / a.width)), Image.LANCZOS)
        b = b.resize((w, int(b.height * w / b.width)), Image.LANCZOS)
        gap = 24
        canvas = Image.new("RGB", (w, a.height + b.height + gap), (255, 255, 255))
        canvas.paste(a, (0, 0))
        canvas.paste(b, (0, a.height + gap))
        canvas.save(os.path.join(os.path.dirname(args.shot_dir), "fig5_system.png"))
        print("fig5_system.png saved")
    except Exception as e:
        print("stitch failed:", e)

    if video_path and os.path.exists(video_path):
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ffmpeg, "-y", "-i", video_path, "-r", "25", "-c:v", "libx264", "-preset", "medium",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("ffmpeg rc", r.returncode, "->", args.video)
        if r.returncode != 0:
            print(r.stderr[-1200:])
        else:
            print("size MB:", round(os.path.getsize(args.video) / 1e6, 2))
    shutil.rmtree(vdir, ignore_errors=True)


if __name__ == "__main__":
    main()
