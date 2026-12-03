import os, sys
import torch
import numpy as np
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
from tqdm import tqdm

training_config = {
    'repr_layers': [34, 35, 36]   # ESMC-600M 有36层，这里提取最后三层
}

# def load_pretrained_esmc_600m(pth_path: str = settings["esm3b_path"], device: torch.device | None = None):
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif isinstance(device,str):
#         device = torch.device(device)
#     model = ESMC_600M_202412(device=device, pth_path=pth_path)
#     if device.type != "cpu":
#         model = model.to(torch.bfloat16)
#     assert isinstance(model, ESMC)
#     return model

def get_esmc_model_tokenizers() -> EsmSequenceTokenizer:
    return EsmSequenceTokenizer()

# def ESMC_600M_202412(device: torch.device | str = "cpu", pth_path: str = settings["esm3b_path"], use_flash_attn: bool = True):
#     with torch.device(device):
#         model = ESMC(
#             d_model=1152,
#             n_heads=18,
#             n_layers=36,
#             tokenizer=get_esmc_model_tokenizers(),
#             use_flash_attn=use_flash_attn,
#         ).eval()
#     state_dict = torch.load(
#         pth_path,
#         map_location=device,
#     )
#     model.load_state_dict(state_dict)

#     return model


def fasta2esm(
        fasta_file,
        output_dir,
        repr_layers:list=training_config['repr_layers'], # esmc-600m-2024-12 has 36 layers
        max_len:int=2048,          # 单条序列长度上限（ESMC 位置上限；超长序列截断）
        per_residue:bool=False,    # 额外保存末层 per-residue 表示 [L,1152] float16
    ):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    name_list=[]
    sequence_list=[]
    fp=open(fasta_file)
    for block in ('\n'+fp.read().strip()).split('\n>'):
        if not block.strip():
            continue
        lines=block.splitlines()
        name_list.append(lines[0].split()[0])
        sequence_list.append(''.join(lines[1:]))
    fp.close()

    Nseq=len(sequence_list)
    n_trunc=sum(1 for s in sequence_list if len(s)>max_len)
    print('Embedding %d sequences from %s to %s'%(Nseq,fasta_file,output_dir))
    if n_trunc:
        print('  注意: %d 条序列超过 %daa，将截断为前 %daa（只影响极少数超长蛋白）'
              %(n_trunc,max_len,max_len))
    print('  长度分布: mean=%d, max=%d'
          %(sum(len(s) for s in sequence_list)//max(Nseq,1),
            max((len(s) for s in sequence_list), default=0)))

    device='cpu'
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device='cuda'

    print("Using "+device)

    client = ESMC.from_pretrained("esmc_600m").to(device)
    # client = load_pretrained_esmc_600m(device=device)
    EMBEDDING_CONFIG = LogitsConfig(
        #sequence=True,
        #return_embeddings=True,
        return_hidden_states=True
    )
    failed=[]
    for n in tqdm(range(Nseq)):
        name=name_list[n]
        safe_name = name.replace('/', '_').replace('\\', '_').replace(':', '_')
        out_file = os.path.join(output_dir, safe_name + ".npy")
        if os.path.isfile(out_file):
            continue    # 断点续传：已提取的跳过（失败重跑时只补缺）
        try:
            result={'name':name,'mean':dict()} # 1152
            if per_residue:
                result['residue']=None
            sequence=sequence_list[n][:max_len]
            protein = ESMProtein(sequence=sequence)
            protein_tensor = client.encode(protein)
            logits_output = client.logits(protein_tensor, EMBEDDING_CONFIG)
            hidden_states = logits_output.hidden_states.mean(axis=2)
            for layer in repr_layers:
                result['mean'][layer]=hidden_states[layer-1][0].cpu(
                    ).to(dtype=torch.float32).numpy()
            if per_residue:
                # 末层 per-residue 表示：hidden_states[l][0] 为 [seq_len(+BOS/EOS), 1152]，
                # 剥掉首尾特殊 token 对齐原始序列长度 L（位置信息保留，供 motif 编码器用）
                L = len(sequence)
                res = logits_output.hidden_states[repr_layers[-1]-1][0].cpu(
                    ).to(dtype=torch.float16).numpy()
                res = res[1:1+L] if res.shape[0] >= L + 2 else res[:L]
                result['residue'] = res
            np.save(out_file, result, allow_pickle=True)
        except Exception as e:
            # 单条失败不中断整批（显存不足/瞬时错误），记录后继续，重跑只补缺
            failed.append(name)
            print('\n  [失败] %s: %s'%(name, e))
            torch.cuda.empty_cache() if device=='cuda' else None
    print('完成: 成功 %d 条, 失败 %d 条%s'
          %(Nseq-len(failed), len(failed),
            ('，重跑同一命令可仅补失败项' if failed else '')))
    return failed

def extract_embeddings(fasta_file):
    fasta2esm( fasta_file, settings['embedding_dir'])
    return

def run_mmseqs(fasta_file:str, fasta_dict:dict, db:str, output_dir:str):
    # taln, tseq
    outfile=os.path.join(output_dir,os.path.basename(fasta_file)+".m6")
    if not os.path.isfile(outfile):
    #if True:
        cmd=settings['mmseqs']+' easy-search --max-seqs 10 -s 5.7 --split-memory-limit 30G '+fasta_file+' '+db+' '+outfile+' '+settings['tmp_dir']+' --format-output query,target,qlen,tlen,alnlen,fident,bits,tseq,tstart --threads 1 -e 1e-2'
        #cmd=settings['mmseqs']+' easy-search -s 5.7 --split-memory-limit 30G '+fasta_file+' '+db+' '+outfile+' '+settings['tmp_dir']+' --format-output query,target,qlen,tlen,alnlen,fident,bits,tseq,tstart --threads 1 -e 1e-2'
        print(cmd)
        os.system(cmd)

    homolog_dict=dict()
    fp=open(outfile)
    for line in fp.read().splitlines():
        query,target,qlen,tlen,alnlen,fident,bits,tseq,tstart=line.split('\t')
        #if tseq==fasta_dict[query]:
            #continue # remove identical
        ID=float(fident)*int(alnlen)/max((int(qlen),int(tlen)))
        if not query in homolog_dict:
            homolog_dict[query]=[]
        elif len(homolog_dict[query])>=4:
        #elif len(homolog_dict[query])>=100:
            continue
        L=len(tseq)
        if L>2048:
            tstart=int(tstart)
            print("db sequence %s (L=%d) too long"%(target,L))
            if tstart+2048<=L:
                tseq=tseq[(tstart-1):(tstart+2047)]
            else:
                tseq=tseq[-2048:]
                
        homolog_dict[query].append((
            ID,
            float(bits),
            tseq.replace('-','')[:2048]
            ))
    fp.close()
    return homolog_dict

def homolog2esm(
        fasta_file:str,
        output_dir:str,
        db:str,
        repr_layers:list=training_config['repr_layers'], # esmc-600m-2024-12 has 36 layers
    ):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    print('running mmseqs')
    
    name_list=[]
    sequence_list=[]
    fasta_dict=dict()
    fp=open(fasta_file)
    for block in ('\n'+fp.read().strip()).split('\n>'):
        if not block.strip():
            continue
        lines=block.splitlines()
        name_list.append(lines[0].split()[0])
        sequence_list.append(''.join(lines[1:]))
        fasta_dict[name_list[-1]]=sequence_list[-1]
    fp.close()
    
    homolog_dict=run_mmseqs(fasta_file, fasta_dict, db, output_dir)
    
    Nseq=len(sequence_list)
    print('Embedding %d sequence from %s to %s'%(Nseq,fasta_file,output_dir))
    
    device='cpu'
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device='cuda'
    
    print("Using "+device)

    client = ESMC.from_pretrained("esmc_600m").to(device)
    # client = load_pretrained_esmc_600m(device=device)
    EMBEDDING_CONFIG = LogitsConfig(
        #sequence=True, 
        #return_embeddings=True, 
        return_hidden_states=True
    )
    for n in tqdm(range(Nseq)):
        name=name_list[n]
        safe_name = name.replace('/', '_').replace('\\', '_').replace(':', '_')
        out_file = os.path.join(output_dir, safe_name + ".npy")
        if os.path.isfile(out_file):
            continue
        #print(out_file)
        result={'name':name,'mean':dict(),'homo':dict()} # 1152
        sequence=sequence_list[n][:2048]
        protein = ESMProtein(sequence=sequence)
        protein_tensor = client.encode(protein)
        logits_output = client.logits(protein_tensor, EMBEDDING_CONFIG)
        hidden_states = logits_output.hidden_states.mean(axis=2)
        for layer in repr_layers:
            result['mean'][layer]=hidden_states[layer-1][0].cpu(
                ).to(dtype=torch.float32).numpy()
        if not name in homolog_dict or len(homolog_dict[name])==0:
        #if False:
            for layer in repr_layers:
                result['homo'][layer]=result['mean'][layer]
        else:
            for layer in repr_layers:
                result['homo'][layer]=np.zeros(len(result['mean'][layer]))
            weight_list=[]
            if name in homolog_dict:
                for ID,bits,sequence in homolog_dict[name]:
                    weight=ID*bits
                    weight_list.append(weight)
                    protein = ESMProtein(sequence=sequence)
                    protein_tensor = client.encode(protein)
                    logits_output = client.logits(protein_tensor, EMBEDDING_CONFIG)
                    hidden_states = logits_output.hidden_states.mean(axis=2)
                    for layer in repr_layers:
                        result['homo'][layer]+=(hidden_states[layer-1][0].cpu(
                            ).to(dtype=torch.float32).numpy())*weight
            if len(weight_list):
                weight=sum(weight_list)
                for layer in repr_layers:
                    result['homo'][layer]/=weight
        np.save(out_file, result, allow_pickle=True)
    return

def extract_homolog_embeddings(fasta_file, db):
    homolog2esm( fasta_file, settings['embedding_dir'], db)
    return

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description='ESMC-600M 序列嵌入提取（支持任意长度 fasta，>2048aa 截断；逐条保存可断点续传）')
    parser.add_argument('--fasta', default='origin_data/all_windows.fasta',
                        help='输入 fasta（窗口 fasta 或全长蛋白 fasta，如 origin_data/Total.fasta）')
    parser.add_argument('--out', default='origin_data/substate/out/',
                        help='输出目录（.npy 每序列一个，含 mean:{34,35,36} 各 1152 维）')
    parser.add_argument('--max-len', type=int, default=2048,
                        help='单条序列长度上限，超出截断（默认 2048）')
    parser.add_argument('--per-residue', action='store_true',
                        help='额外保存末层 per-residue 表示 [L,1152] float16（P1 位点编码升级用）')
    args = parser.parse_args()
    fasta2esm(args.fasta, args.out, max_len=args.max_len, per_residue=args.per_residue)
