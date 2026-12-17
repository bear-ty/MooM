"""Portable offline player using the exported trajectories and their FK."""
import json
from pathlib import Path
import numpy as np
from .contact import fk, structure
from .codec import LAYOUT

def build(folder, tracks):
    # Store binary millimetres relative to each pelvis, plus float root positions.
    import base64
    def encode(a):
        return base64.b64encode(a.tobytes()).decode('ascii')
    data = {}
    for name,track in tracks.items():
        if name=='atlas_v4':
            continue
        nodes,feet = structure(name)
        root = track['root_trans']
        pts = fk(track,name,full=True)
        sites,_,_ = fk(track,name)
        pts = np.concatenate([pts,sites],1)
        parents = [node[0] for node in nodes]+[leg[0] for leg in feet]
        data[LAYOUT[name]['name']] = dict(n=len(root),par=parents,
            height=LAYOUT[name]['height'], r=encode(root.astype('<f4')),
            q=encode(np.rint((pts-root[:,None])*1000).astype('<i2')))
    if data:
        template = Path(__file__).with_name('player.html').read_text(encoding='utf-8')
        metadata = folder/'motion.json'
        if metadata.exists():
            info = json.loads(metadata.read_text(encoding='utf8'))
            if info.get('video',{}).get('world_quality')=='review':
                template = template.replace('</header>', '</header><p role="alert" style="color:#8a4810;'
                    'background:#fff3cf;border-radius:8px;padding:12px">Review camera tracking before use. '
                    'The estimated world trajectory may drift. See motion.json for details.</p>')
        (folder/'preview.html').write_text(template.replace('/*motion*/',json.dumps(data)),encoding='utf-8')
