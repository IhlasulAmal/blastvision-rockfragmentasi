from pathlib import Path
from PIL import Image, ImageDraw
import zipfile

root = Path(r'E:\01_Projects\Bom\CV')
preview = root / '_inspection'
preview.mkdir(exist_ok=True)
zip_path = root / 'z78ghz96bn-1.zip'
selected = ['A23.jpg','A26.jpg','A27.jpg','rock/A35.jpg','rock/1.jpg','rock/10.JPG','rock/18.JPG','rock/36.JPG','rock/100.JPG','rock/197.JPG']
with zipfile.ZipFile(zip_path) as z:
    for name in selected:
        out = preview / Path(name).name
        out.write_bytes(z.read(name))
ims=[]
for p in [preview / Path(x).name for x in selected]:
    im=Image.open(p).convert('RGB')
    im.thumbnail((500,350))
    c=Image.new('RGB',(520,390),'white')
    c.paste(im,((520-im.width)//2,25))
    ImageDraw.Draw(c).text((10,5),p.name,fill='black')
    ims.append(c)
out=Image.new('RGB',(1040,1170),'white')
for i,im in enumerate(ims): out.paste(im,((i%2)*520,(i//2)*390))
out.save(preview/'contact_sheet.jpg',quality=92)
print(preview/'contact_sheet.jpg')
print('selected',len(selected))
