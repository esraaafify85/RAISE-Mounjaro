"""Extract the ten storyboard frames from the intervention video (requires ffmpeg)."""
import subprocess, os
os.makedirs('figures/frames', exist_ok=True)
times = [6, 21, 33, 48, 57, 72, 87, 96, 105, 141]
for i, t in enumerate(times, 1):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(t), '-i', 'video/Mounjaro_Awareness_Video_S1.mp4',
                    '-frames:v', '1', '-vf', 'crop=480:480:0:184,scale=300:300', f'figures/frames/f{i}.png'], check=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.image as im
lab = ['(a) 0:06 Frustration with\nexercise', '(b) 0:21 Social-media ad: "fastest\nway", "no side effects"', '(c) 0:33 Non-prescription\nrequest at pharmacy',
       '(d) 0:48 Online purchase\nand self-injection', '(e) 0:57 Adverse effects\n(nausea, vomiting)', '(f) 1:12 Physician\nconsultation',
       '(g) 1:27 Indications: type 2\ndiabetes and obesity', '(h) 1:36 Eligibility: history,\nHbA1c, kidney, allergy',
       '(i) 1:45 Unsuitable users\n(e.g., children, underweight)', '(j) 2:21 Take-home checklist']
f, ax = plt.subplots(2, 5, figsize=(11, 5.4))
for k, a in enumerate(ax.flat):
    a.imshow(im.imread(f'figures/frames/f{k+1}.png')); a.axis('off'); a.set_title(lab[k], fontsize=8)
f.tight_layout(); f.savefig('figures/fig0_storyboard.png', dpi=200); print('storyboard saved')
