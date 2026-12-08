from pathlib import Path
import hashlib,json
import numpy as np
# 这里的偏移以 ViewGauss 的 10 Hz 帧为单位；GaussAV 的对应值为 6、15、30、60、90、150 帧。
HORIZONS=np.array([2,5,10,20,30,50])
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8');tmp.replace(path)
