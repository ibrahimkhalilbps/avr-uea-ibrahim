"""Ibrahim Train - late-fusion recogniser and evaluate on held-out clips."""
import csv,json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,f1_score,ConfusionMatrixDisplay
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,LabelEncoder
import config as cfg
from avsr_core import find_dataset,clean_label_counts,load_clip,feature_vectors,audio_vector,make_noise,fusion_scores

def model():
    return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(96,48),alpha=.01,max_iter=220,random_state=cfg.RANDOM_SEED))

def save_csv(name,rows):
    with open(cfg.RESULTS_DIR/name,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def train(clips,train_idx,val_idx,test_idx):
    enc=LabelEncoder().fit([c.label for c in clips]); y=enc.transform([c.label for c in clips])
    tr,va,te=[np.asarray(i) for i in (train_idx,val_idx,test_idx)]
    variants=[]; models={}; matrices={}
    for variant in cfg.VISUAL_VARIANTS:
        x=np.stack([feature_vectors(c,variant)[1] for c in clips]); m=model();m.fit(x[tr],y[tr]);pred=m.predict(x[va]);
        variants.append(dict(variant=variant,validation_accuracy=accuracy_score(y[va],pred),macro_f1=f1_score(y[va],pred,average='macro',zero_division=0)))
        models[variant]=m;matrices[variant]=x
    best=max(variants,key=lambda r:r['validation_accuracy'])['variant']; visual=models[best];v=matrices[best]
    save_csv('visual_ablation_validation.csv',variants)
    fig,ax=plt.subplots();ax.bar([r['variant'] for r in variants],[r['validation_accuracy'] for r in variants]);ax.set(ylim=(0,1),ylabel='Validation accuracy',title='DCT coefficient optimisation');fig.tight_layout();fig.savefig(cfg.FIGURES_DIR/'visual_comparison.png',dpi=250);plt.close(fig)
    conditions=[('clean',None)]+[(k,d) for k in cfg.NOISE_TYPES for d in cfg.NOISE_LEVELS_DB]
    def audio_matrix(indices,kind,db,seed):
        return np.stack([audio_vector(clips[i],None if kind=='clean' else make_noise(clips[i].audio,db,kind,seed+j)) for j,i in enumerate(indices)])
    # Single compensation method: noise augmentation. Clean-trained control is evaluation only.
    clean=model();clean.fit(audio_matrix(tr,'clean',None,0),y[tr]);
    augmented=model();augmented.fit(np.concatenate([audio_matrix(tr,k,d,10000+j*10000) for j,(k,d) in enumerate(conditions)]),np.tile(y[tr],len(conditions)))
    pv=visual.predict_proba(v[va]);weights=[]
    validation=[augmented.predict_proba(audio_matrix(va,k,d,200000+j*10000)) for j,(k,d) in enumerate(conditions)]
    for w in cfg.LAMBDA_OPTIONS:
        weights.append(dict(audio_weight=w,validation_accuracy=float(np.mean([accuracy_score(y[va],fusion_scores(pa,pv,w).argmax(1)) for pa in validation]))))
    lam=max(weights,key=lambda r:r['validation_accuracy'])['audio_weight'];save_csv('fusion_weight_validation.csv',weights)
    pv=visual.predict_proba(v[te]);rows=[]
    for j,(k,d) in enumerate(conditions):
        for repeat in range(1 if k in ('clean','hum') else 3):
            x=audio_matrix(te,k,d,400000+j*10000+repeat*1000);pa=augmented.predict_proba(x)
            predictions={'audio_clean_trained_control':clean.predict(x),'audio_only':pa.argmax(1),'visual_only':pv.argmax(1),'late_fusion':fusion_scores(pa,pv,lam).argmax(1)}
            for name,pred in predictions.items():
                rows.append(dict(noise=k,snr_db=d,repeat=repeat,method=name,accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average='macro',zero_division=0),n_test=len(te)))
                if k=='clean' and name!='audio_clean_trained_control':
                    fig,ax=plt.subplots(figsize=(10,9));ConfusionMatrixDisplay.from_predictions(y[te],pred,labels=np.arange(len(enc.classes_)),display_labels=enc.classes_,xticks_rotation=90,ax=ax,colorbar=False);ax.set_title(name+' — clean held-out data');fig.tight_layout();fig.savefig(cfg.FIGURES_DIR/f'cm_{name}.png',dpi=200);plt.close(fig)
    save_csv('accuracy_by_noise.csv',rows)
    for k in cfg.NOISE_TYPES:
        fig,ax=plt.subplots();ds=sorted(cfg.NOISE_LEVELS_DB)
        for name in predictions:
            ax.plot(ds,[np.mean([r['accuracy'] for r in rows if r['noise']==k and r['snr_db']==d and r['method']==name]) for d in ds],'o-',label=name.replace('_',' '))
        ax.set(xlabel='SNR (dB)',ylabel='Held-out accuracy',ylim=(0,1),title=k+' noise');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(cfg.FIGURES_DIR/f'accuracy_vs_snr_{k}.png',dpi=250);plt.close(fig)
    bundle=dict(schema='landmark-dct-v2',acoustic=augmented,visual=visual,label_encoder=enc,variant=best,late_weight=lam)
    joblib.dump(bundle,cfg.MODELS_DIR/'late_fusion.joblib')
    (cfg.RESULTS_DIR/'experiment_summary.json').write_text(json.dumps(dict(vocabulary=enc.classes_.tolist(),class_count=len(enc.classes_),total_recordings=len(clips),visual_feature=best,audio_weight=lam,training=len(tr),validation=len(va),testing=len(te),clean_results=[r for r in rows if r['noise']=='clean']),indent=2))
    print('Selected',best,'audio weight',lam,'; model and actual results saved.')
    return bundle

def main():
    from dataset_split import verified_split
    entries = verified_split()
    import shutil
    shutil.copy2(cfg.SPLIT_DIR/"split_manifest.csv", cfg.RESULTS_DIR/"split_manifest.csv")
    pairs = [(p,l) for p,l,_ in entries]
    tr,va,te = [np.array([i for i,(_,_,part) in enumerate(entries) if part == name])
                for name in ('training','validation','testing')]
    clips=[]
    for j,(p,l) in enumerate(pairs):
        print(f'Extracting {j+1}/{len(pairs)}: {p.parent.name}/{p.name}',flush=True);clips.append(load_clip(p,l))
    train(clips,tr,va,te)
if __name__=='__main__':main()
