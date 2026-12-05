import json,subprocess,pathlib,concurrent.futures
import pandas as pd,numpy as np
root=pathlib.Path('/Users/sohnjooho/Desktop/School/CSE/4-2/Principles of Deep Learning')
r=root/'data/raw/soccertrack/kaggle'; out=root/'reports';out.mkdir(exist_ok=True)
def audit(p):
 d=pd.read_csv(p,header=[0,1,2],index_col=0)
 v=r/'top_view/videos'/(p.stem+'.mp4')
 s=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames,duration','-of','json',str(v)]))['streams'][0]
 n=int(s['nb_frames']);a,b=map(int,s['r_frame_rate'].split('/'));fps=a/b
 x=dict(clip=p.stem,width=s['width'],height=s['height'],fps=fps,video_frames=n,duration=float(s['duration']),label_rows=len(d),first_label=int(d.index.min()),last_label=int(d.index.max()),duplicate_frames=int(d.index.duplicated().sum()),missing_frame_rows=n-len(d))
 x['extra_frame_rows']=int(((d.index<1)|(d.index>n)).sum()); x['unlabeled_video_frames']=int(len(set(range(1,n+1))-set(d.index)))
 x['all_label_rows']=len(d);d=d.loc[(d.index>=1)&(d.index<=n)];x['label_rows']=len(d)
 ball=d['BALL']['BALL']; valid=ball.notna().all(axis=1);missing=~valid
 groups=(missing!=missing.shift()).cumsum();lengths=missing.groupby(groups).sum()
 x.update(ball_missing=int(missing.sum()),ball_missing_rate=float(missing.mean()),ball_max_missing_run=int(lengths.max()),ball_width_median=float(ball.loc[valid,'bb_width'].median()),ball_height_median=float(ball.loc[valid,'bb_height'].median()))
 for kind,teams in [('player',['0','1']),('ball',['BALL'])]:
  total=invalid=outside=empty=0
  for team,id in d.columns.droplevel(2).unique():
   if team not in teams:continue
   q=d[team][id];valid=q.notna().all(axis=1);total+=int(valid.sum());empty+=int((~valid).sum())
   invalid+=int(((q.bb_width<=0)|(q.bb_height<=0)).sum())
   outside+=int((valid&((q.bb_left<0)|(q.bb_top<0)|(q.bb_left+q.bb_width>s['width'])|(q.bb_top+q.bb_height>s['height']))).sum())
  x.update({kind+'_valid_boxes':total,kind+'_missing_boxes':empty,kind+'_invalid_sizes':invalid,kind+'_outside_boxes':outside})
 return x
files=sorted(p for p in (r/'top_view/annotations').glob('*.csv') if (r/'top_view/videos'/(p.stem+'.mp4')).exists())
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(audit,files))
df=pd.DataFrame(rows);df.to_csv(out/'soccertrack_clip_audit.csv',index=False)
g=[]
for p in sorted((r/'GNSS').glob('*.csv')):
 d=pd.read_csv(p,header=[0,1,2],index_col=0);ts=pd.to_timedelta(d.index);step=ts.to_series().diff().dt.total_seconds()
 g.append(dict(file=p.name,rows=len(d),duplicate_timestamps=int(d.index.duplicated().sum()),start=str(d.index[0]),end=str(d.index[-1]),median_step_seconds=float(step.median()),missing_values=int(d.isna().sum().sum()),columns=len(d.columns)))
pd.DataFrame(g).to_csv(out/'soccertrack_gnss_audit.csv',index=False)
summary=dict(clips=len(rows),video_frames=int(df.video_frames.sum()),duration_seconds=float(df.duration.sum()),label_rows=int(df.label_rows.sum()),extra_frame_rows=int(df.extra_frame_rows.sum()),unlabeled_video_frames=int(df.unlabeled_video_frames.sum()),ball_missing=int(df.ball_missing.sum()),ball_missing_rate=float(df.ball_missing.sum()/df.label_rows.sum()),ball_max_missing_run=int(df.ball_max_missing_run.max()),player_missing_boxes=int(df.player_missing_boxes.sum()),player_outside_boxes=int(df.player_outside_boxes.sum()),ball_outside_boxes=int(df.ball_outside_boxes.sum()),fps_values=sorted(df.fps.unique().tolist()),resolutions=df[['width','height']].drop_duplicates().values.tolist(),gnss_files=len(g),gnss_rows=sum(x['rows'] for x in g),gnss_missing_values=sum(x['missing_values'] for x in g),gnss_duplicate_timestamps=sum(x['duplicate_timestamps'] for x in g))
(out/'soccertrack_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('Worst ball missing:',df.nlargest(5,'ball_missing_rate')[['clip','ball_missing_rate','ball_max_missing_run']].to_string(index=False))
