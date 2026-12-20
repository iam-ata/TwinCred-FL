import pandas as pd

df = pd.read_csv('runs/master_matrix/client_screening_round.csv')
for d in ['CICIoT2023', 'Edge-IIoTset']:
    print(f"\n==========================================")
    print(f"=== {d} RISK & CREDIBILITY BREAKDOWN ===")
    print(f"==========================================")
    sub = df[df['dataset'] == d]
    for att in ['sign_flip', 'gaussian_noise', 'label_flip', 'model_replacement']:
        s_att = sub[sub['attack_type'] == att]
        adv = s_att[s_att['is_adversary'] == True]
        ben = s_att[s_att['is_adversary'] == False]
        print(f"[{att:<18}]")
        print(f"  Adversary -> Risk: {adv['risk'].mean():.4f} (std: {adv['risk'].std():.4f}, max: {adv['risk'].max():.4f}) | Harm: {adv['harm'].mean():.4f} | Credibility: {adv['credibility'].mean():.4f}")
        print(f"  Benign    -> Risk: {ben['risk'].mean():.4f} (std: {ben['risk'].std():.4f}, max: {ben['risk'].max():.4f}) | Harm: {ben['harm'].mean():.4f} | Credibility: {ben['credibility'].mean():.4f}")
