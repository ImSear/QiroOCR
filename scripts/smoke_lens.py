"""Remote smoke test using only generated, non-private text, never reference frames."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from PIL import Image,ImageDraw,ImageFont
from qiroocr.config import AppConfig
from qiroocr.lens.client import LensClient
image=Image.new('RGB',(900,160),'white')
ImageDraw.Draw(image).text((25,30),'LENSTEST 12345',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',65),fill='black')
path=ROOT/'reports/lens-synthetic.png';image.save(path)
cfg=AppConfig.load(ROOT/'reports/lens-smoke-config.json');cfg.lens.update(timeout_s=20,retries=0,cache_enabled=False)
client=LensClient(cfg);before=time.monotonic()
try:
    text=client.ocr(path,lang='en');report={'ok':bool(text),'text':text,'input':'Generated LENSTEST 12345, no private/reference material'}
except Exception as exc:report={'ok':False,'error':str(exc),'input':'Generated LENSTEST 12345, no private/reference material'}
finally:client.close()
report['elapsed_s']=time.monotonic()-before
(ROOT/'reports/lens-smoke.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
