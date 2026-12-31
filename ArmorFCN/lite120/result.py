from sim import *
import csv,hashlib
configs=json.loads((d/'config.json').read_text())
names=list(configs)
labels=dict(zip(names,['原 FP32','双模型 INT8','双模型 INT8 调线程','检测 INT8＋分类 FP32','FP32 调线程']))
def read(path):
    with (d/(path+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def collect():
    rows=[];data={k:[] for k in names};timing={k:[] for k in names}
    for i in ids:
        if not (d/f'frames{i}.csv').exists():continue
        frames=read(f'frames{i}');blocks=read(f'cpu{i}')
        for k in names:
            batch=[r for r in frames if r['model']==k]
            assert [int(r['frame']) for r in batch]==list(range(len(frames)//len(names)))
            a=np.array([[float(r[x]) for x in 'prep det decode warp cls temporal total service response'.split()] for r in batch])
            with (d/f'{k}_{i}.jsonl').open() as f:assert [json.loads(x)[0] for x in f]==list(a[:,-2])
            c=np.array([[float(r[x]) for x in ['count','cpu_seconds','wall_seconds']] for r in blocks if r['model']==k])
            assert int(c[:,0].sum())==len(a)
            data[k].append(a);timing[k].append(c)
            rows.append(metrics(k,i,a,c))
    if not data[names[0]]:return
    for k in names:
        r=metrics(k,'all',np.concatenate(data[k]),np.concatenate(timing[k]));rows.append(r)
        print(k,r['frames'],*[round(r[j],3) for j in 'mean p95 p99 cpu_pct late_pct hz'.split()])
    with (d/'performance.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(k,i,a,c):
    n=len(a);t=a[:,-2];r=a[:,-1];_,use,wall=c.sum(0)
    return dict(model=k,video=i,frames=n,mean=t.mean(),p50=np.percentile(t,50),p95=np.percentile(t,95),p99=np.percentile(t,99),capacity=1000/t.mean(),cpu_pct=100*use/wall/os.cpu_count(),cpu_cores=use/wall,cpu_ms=1000*use/n,hz=n/wall,service_over_pct=100*np.mean(t>1000/120),late_pct=100*np.mean(r>1000/120),late_frames=int(sum(r>1000/120)),response95=np.percentile(r,95),response99=np.percentile(r,99),prep=a[:,0].mean(),det=a[:,1].mean(),warp=a[:,3].mean(),cls=a[:,4].mean())
def report():
    for r in read('old'):assert hashlib.sha256(Path(r['Path']).read_bytes()).hexdigest().upper()==r['Hash']
    p={(r['model'],r['video']):r for r in read('performance')}
    s={(r['model'],r['video']):r for r in read('summary')}
    pos={(r['model'],r['video']):r for r in read('position')}
    audit=read('audit')
    assert all(int(p[k,'all']['frames'])==18664 for k in names)
    lines=[];add=lines.append
    def table(head,rows):
        add('');add('| '+' | '.join(head.split())+' |');add('|'+'---|'*len(head.split()))
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add('')
    def fmt(r,fields):
        return [f'{float(r[x[1:]]):.3%}' if x.startswith('%') else f'{float(r[x]):.3f}' for x in fields.split()]
    add('# V2.2-Lite 模拟 1440×1080 输入与 120 Hz 调度实测')
    add('Windows x64，i9-14900HX，32 个逻辑处理器，OpenVINO 2026.5.1 CPU 单流。每组 8 段共 18,664 帧，独立进程，按最多 72 帧分块轮换运行。各段预热 10 帧并重置跟踪器，段内持续跟踪。输出容量未溢出，不插帧、不跳帧。此次结果只适用于本机。')
    add('## 计算耗时与 CPU 占用')
    table('版本 预处理/检测线程 均值ms P95ms P99ms 计算能力FPS 进程CPU% 等效逻辑核 CPU毫秒/帧',[[labels[k],f'{configs[k][1]}/{configs[k][2]}',*fmt(p[k,'all'],'mean p95 p99 capacity cpu_pct cpu_cores cpu_ms')] for k in names])
    add('计算耗时为从 BGR 输入到 DLL 返回结果，包含接口调用。计算能力为 1000 除以平均毫秒数。CPU 由进程用户态与内核态 CPU 时间之和除以测试窗口墙钟时间及 32 计算，包含节拍等待、结果复制和线程自旋，不含另一个进程中的解码和画面生成。等效核数是平均消耗的逻辑核时间，不区分 P 核和 E 核。')
    add('## 120 Hz 按期完成情况')
    table('版本 实测输出Hz 纯处理超时% 响应P95ms 响应P99ms 错过期限帧数 错过期限%',[[labels[k],*fmt(r,'hz service_over_pct response95 response99'),r['late_frames'],*fmt(r,'late_pct')] for k in names for r in [p[k,'all']]])
    add('按每 8.333 ms 发布一帧，以计划发布时间至 DLL 返回作为响应延迟，包含唤醒偏差和前帧积压。超过下一帧计划时刻算错过期限。每块开始重新建立时钟，块间视频解码和切换不计时，不能等同持续相机测试。')
    add('## 精度与位置')
    table('版本 匹配数 漏检代理 未匹配预测 共同数字准确率 联合命中率 共同跳号率 共同角点均差px P95角点px',[[labels[k],r['matched'],*fmt(r,'%miss_rate %unmatched_pred_rate %common_accuracy %joint_rate %common_flip_rate'),*fmt(pos[k,'all'],'mean_px p95_px')] for k in names for r in [s[k,'all']]])
    first=s['FP32','all']
    add(f"自动参考共 {first['reference']} 个，五组共同匹配 {first['common_targets']} 个。预测坐标映回原 3240×1380 区域，按颜色与外接框 IoU ≥ 0.5 匹配，排除 04 固定胶带。联合命中率为检测匹配且数字正确数量占全部参考的比例。07 等视频有自动漏标，每段只有一个号码。数字正确率和误检代理不能外推到真实多目标交会。")
    def count(k):
        a=[r for r in audit if r['model']==k];assert len(a)==64
        return [labels[k],len(a),*[sum(int(r[x]) for r in a) for x in 'targets matched false missed ignored digit_correct'.split()]]
    table('版本 抽查帧数 标记目标 匹配 误检 漏检 忽略 数字正确',[count(k) for k in names])
    add('## 输入模拟和量化')
    add('原 4K 图像截取 [680:2060,300:3540]，等比缩放至 1440×613，上下补 233 和 234 行灰色 114。保留原视野，不能模拟相机曝光、传输、噪声和实际有效画面占比。04、07、20、22 约 60 Hz，其余约 120 Hz，统一按 120 Hz 回放，时序模块同设 120。')
    add('NNCF 3.5.0 训练后量化，MIXED，校准用 v1 训练集 244 张检测图片和 365 张数字图片，已排除测试视频。运行图验证检测器 33 个卷积采用 u8 激活与 i8 权重，另 8 个保留浮点，分类器 5 个卷积与 1 个全连接采用 8 位。原始 FP32 权重与 DLL 经哈希复核未改变。所有组数字分类为单线程。')
    add('试验前用验证集抽样测试 28 组设置，见 sweep.csv。原版调用旧 DLL，新版使用独立编译 DLL，另对 2.5 倍缩放展开三项加权计算。调线程组采用预处理 3、检测 4。')
    add('## 分视频结果')
    table('视频 版本 帧数 均值ms P95ms P99ms CPU% 错过期限% 匹配数字准确率 联合命中率',[[i,labels[k],r['frames'],*fmt(r,'mean p95 p99 cpu_pct late_pct'),*fmt(s[k,i],'%digit_accuracy %joint_rate')] for i in map(str,ids) for k in names for r in [p[k,i]]])
    add('## 第 14 段卡顿复测')
    add('原测试 FP32 调线程组在第 14 段 2088–2159 帧用时 3.089 秒，第 2142 帧处理耗时 539.871 ms。该块完整保留在总体结果中。下表对五组分别连续循环重放相同的 72 帧 20 次，固定 120 Hz，单组 1,440 帧，中间不重置时钟。重放只检查性能与卡顿，不用于评估精度。')
    table('版本 平均ms P95ms P99ms 最大ms 响应P99ms 错过期限帧数 实测Hz CPU%',[[labels[r['version']],*fmt(r,'mean p95 p99 max response99'),r['late'],*fmt(r,'hz cpu')] for r in read('replay')])
    add('量化首次运行在写完文件和验证执行图后退出异常。增加显式释放后，独立加载、运行图核验和各组 C++ 推理均通过。')
    (d/'评测报告.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':
    collect()
    if 'final' in sys.argv:report()
