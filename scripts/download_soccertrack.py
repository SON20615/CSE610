import json,pathlib,requests,concurrent.futures,hashlib,time,zipfile
from urllib.parse import quote
root=pathlib.Path('/Users/sohnjooho/Desktop/School/CSE/4-2/Principles of Deep Learning/data/raw/soccertrack/kaggle')
a=json.load(open(pathlib.Path(__file__).with_name('soccertrack_kaggle_file_list.json')))['datasetFiles']
items=[x for x in a if x['name'].startswith(('top_view/annotations/','top_view/videos/','GNSS/')) or x['name'].endswith('keypoints.json')]
print('FILES',len(items),'BYTES',sum(x['totalBytes'] for x in items),flush=True)
def run(x):
 p=root/x['name'];p.parent.mkdir(parents=True,exist_ok=True)
 for attempt in range(3):
  try:
   tmp=pathlib.Path(str(p)+'.part')
   if tmp.exists() and zipfile.is_zipfile(tmp):
    try:
     with zipfile.ZipFile(tmp) as z: data=z.read(z.namelist()[0])
     if len(data)==x['totalBytes']: p.write_bytes(data);tmp.unlink()
    except Exception: pass
   if not p.exists() or p.stat().st_size!=x['totalBytes']:
    url='https://www.kaggle.com/api/v1/datasets/download/atomscott/soccertrack/'+quote(x['name'],safe='')
    with requests.get(url,stream=True,timeout=(20,90)) as r:
     r.raise_for_status()
     with open(str(p)+'.part','wb') as f:
      for chunk in r.iter_content(1024*1024): f.write(chunk)
    tmp=pathlib.Path(str(p)+'.part')
    if zipfile.is_zipfile(tmp):
     with zipfile.ZipFile(tmp) as z:
      names=z.namelist()
      if len(names)!=1: raise ValueError('unexpected ZIP members')
      data=z.read(names[0])
     tmp.write_bytes(data)
    if tmp.stat().st_size!=x['totalBytes']: raise ValueError('size mismatch '+str(tmp.stat().st_size))
    tmp.replace(p)
   x['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();print('OK',x['name'],flush=True);return x
  except Exception as e:
   if attempt==2: x['error']=str(e);print('FAIL',x['name'],str(e),flush=True);return x
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(run,items))
(root/'download_manifest.json').write_text(json.dumps(results,indent=2));print('FINISHED',len(results),'failures',sum('error' in x for x in results),flush=True)
