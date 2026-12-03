
from collections import Counter
import shutil
import config as cfg
from dataset_split import prepare, inventory
import csv
if __name__ == '__main__':
    _, report = inventory(cfg.DATA_DIR)
    with (cfg.RESULTS_DIR/'dataset_inventory.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['label','available','status','training','validation','testing']);w.writeheader();w.writerows(report)
    for r in report:
        print(f"{r['label']}: {r['available']} videos | {r['status']}")
    entries=prepare()
    classes=len({label for _,label,_ in entries})
    print(f'Included vocabulary: {classes}; total usable recordings: {len(entries)}')
    if classes != 20: print('WARNING: Assessment specifies 20 words; report actual vocabulary.')
    shutil.copy2(cfg.SPLIT_DIR/'split_manifest.csv',cfg.RESULTS_DIR/'split_manifest.csv')
    print('Prepared dataset:',cfg.SPLIT_DIR)
    print(dict(Counter(part for _,_,part in entries)))
    print('Original recordings preserved. Run 02_train_evaluate.py after quality checks.')
