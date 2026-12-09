"""Fixed candidate settings, declared before looking at benchmark scores."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
# 実験ごとの出力先とseed。未指定なら2026-11-05の既存実験(再現用の既定値)。
# 新データでは SL_BENCH_OUT と SL_BENCH_SEED を環境変数で渡す(子プロセスにも継承される)。
BENCH_OUT=Path(os.environ.get('SL_BENCH_OUT') or ROOT/'reports/model_benchmark_20261105').resolve()
SEED=int(os.environ.get('SL_BENCH_SEED') or 20261105)
CATALOG=ROOT/'reports/model_survey_expanded_20261105/catalog.json'


def registry():
    rows=json.loads(CATALOG.read_text())['models']
    byname={r['name']:r for r in rows}
    specs={}
    def add(key,kind,cls='',params=None,view='strict',note=''):
        row=next(r for r in rows if r['id']==f'SL{key:03}') if isinstance(key,int) else byname[key]
        specs[row['id']]=dict(id=row['id'],name=row['name'],kind=kind,cls=cls,
                              params=params or {},view=view,adaptation=note)
    def sk(n,cls,**kw):add(n,'sklearn',cls,kw)
    sk(1,'sklearn.discriminant_analysis.LinearDiscriminantAnalysis',solver='lsqr',shrinkage='auto')
    add(2,'oas_lda')
    sk(3,'sklearn.discriminant_analysis.LinearDiscriminantAnalysis',solver='svd')
    sk(4,'sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis',reg_param=.1)
    sk(5,'sklearn.linear_model.LogisticRegression',C=1,max_iter=1000)
    sk(6,'sklearn.linear_model.RidgeClassifier',alpha=1)
    sk(7,'sklearn.svm.LinearSVC',C=1,max_iter=5000)
    sk(8,'sklearn.svm.SVC',C=1,kernel='rbf',gamma='scale')
    sk(9,'sklearn.svm.SVC',C=1,kernel='poly',degree=3,gamma='scale')
    sk(10,'sklearn.neighbors.KNeighborsClassifier',n_neighbors=3)
    sk(11,'sklearn.neighbors.KNeighborsClassifier',n_neighbors=3,weights='distance')
    sk(12,'sklearn.neighbors.NearestCentroid')
    sk(13,'sklearn.naive_bayes.GaussianNB')
    sk(14,'sklearn.gaussian_process.GaussianProcessClassifier',max_iter_predict=100)
    add(15,'gmm')
    sk(16,'sklearn.tree.DecisionTreeClassifier',max_depth=4,min_samples_leaf=2)
    sk(17,'sklearn.ensemble.RandomForestClassifier',n_estimators=128,min_samples_leaf=2)
    sk(18,'sklearn.ensemble.ExtraTreesClassifier',n_estimators=128,min_samples_leaf=2)
    sk(19,'sklearn.ensemble.AdaBoostClassifier',n_estimators=64)
    sk(20,'sklearn.ensemble.GradientBoostingClassifier',n_estimators=64,max_depth=2)
    sk(21,'sklearn.ensemble.HistGradientBoostingClassifier',max_iter=64,min_samples_leaf=3,max_leaf_nodes=7)
    sk(22,'xgboost.XGBClassifier',n_estimators=64,max_depth=3,learning_rate=.1,verbosity=0)
    sk(23,'lightgbm.LGBMClassifier',n_estimators=64,num_leaves=7,min_child_samples=3,verbosity=-1)
    sk(24,'catboost.CatBoostClassifier',iterations=64,depth=4,verbose=False,allow_writing_files=False,thread_count=1)
    sk(25,'sklearn.neural_network.MLPClassifier',hidden_layer_sizes=[32],alpha=.01,solver='lbfgs',max_iter=500)
    add(26,'tabpfn',params={'device':'cpu','n_estimators':4,'model_path':str(ROOT/'.benchmark-model-cache/tabpfn-v2-classifier.ckpt')})
    def ae(key,folder,cls,**kw):
        add(key,'aeon',f'aeon.classification.{folder}.{cls}',kw,'env',
            '4×100の20ms RMS包絡。単変量実装はch別モデルの確率平均。計算量を制限した設定で原論文の再現ではない。')
    ae(27,'distance_based','KNeighborsTimeSeriesClassifier',distance='dtw',n_neighbors=3)
    ae(28,'distance_based','KNeighborsTimeSeriesClassifier',distance='ddtw',n_neighbors=3)
    add(29,'gak',view='env')
    add(30,'shapelets',params={'max_iter':40,'batch_size':64,'n_shapelets_per_size':{10:8,20:8}},view='env',note='40epoch固定の探索用。最適化収束を保証しない。')
    ae(31,'convolution_based','RocketClassifier',n_kernels=1008)
    ae(32,'convolution_based','MiniRocketClassifier',n_kernels=1008)
    ae(33,'convolution_based','MultiRocketClassifier',n_kernels=1008)
    ae(34,'convolution_based','HydraClassifier',n_kernels=8,n_groups=16)
    ae(35,'convolution_based','Arsenal',n_kernels=1008,n_estimators=5)
    ae(36,'interval_based','TimeSeriesForestClassifier',n_estimators=32)
    ae(37,'interval_based','CanonicalIntervalForestClassifier',n_estimators=32)
    ae(38,'interval_based','DrCIFClassifier',n_estimators=32)
    ae(39,'dictionary_based','BOSSEnsemble',max_ensemble_size=10,max_win_len_prop=.5)
    ae(40,'dictionary_based','MUSE')
    ae(41,'dictionary_based','TemporalDictionaryEnsemble',n_parameter_samples=10,max_ensemble_size=5,randomly_selected_params=5)
    ae(42,'hybrid','HIVECOTEV2',stc_params={'n_shapelet_samples':256,'max_shapelets':32},
       drcif_params={'n_estimators':16},arsenal_params={'n_estimators':3,'n_kernels':1008},
       tde_params={'n_parameter_samples':10,'max_ensemble_size':5,'randomly_selected_params':5})
    ae(43,'feature_based','Catch22Classifier')
    ae(44,'feature_based','TSFreshClassifier',default_fc_parameters='efficient',relevant_feature_extractor=False)
    specs['SL044'].update(kind='tsfresh_cached',view='tsfresh',params={'feature_set':'efficient','alpha':1},
                          adaptation='20ms RMS包絡から試行ごとに独立なtsfresh特徴を抽出・保存。欠損補完、標準化、Ridgeの学習は各学習集合内だけ。')
    for n,arch,view in [(45,'cnn','env'),(46,'image','stft'),(47,'image','cwt'),
                        (51,'tcn','env'),(52,'lstm','env'),(53,'bilstm','env'),
                        (54,'gru','env'),(55,'bigru','env'),(56,'cnn_lstm','env'),
                        (57,'cnn_gru','env'),(58,'transformer','env'),(59,'conformer','env'),
                        (60,'eegnet','wave'),(62,'mlp','mfcc')]:
        add(n,'torch_custom',arch,{'epochs':60,'width':32},view,
            '母音分類用の小型構成を新規学習。論文固有システムや公開checkpointの再現ではない。60epoch固定、1 seed。')
    for n,cls,kw in [(48,'FCNClassifier',{'n_filters':[16,32,16]}),
                     (49,'ResNetClassifier',{'n_filters':[16,32,32]}),
                     (50,'InceptionTimeClassifier',{'n_classifiers':1,'n_filters':8,'depth':3})]:
        ae(n,'deep_learning',cls,n_epochs=40,batch_size=64,**kw)
        specs[f'SL{n:03}']['kind']='aeon_deep'
        specs[f'SL{n:03}']['adaptation']='公式実装の小型構成、40epoch固定・1 seed。原論文の学習条件の再現ではない。'
    add(76,'riemann','pyriemann.classification.MDM',{'metric':'riemann'},'cov')
    add(77,'tangent_svm',view='cov')
    for key,cls in [('FgMDM','FgMDM'),('Riemannian kNN','KNearestNeighbor'),
                    ('Riemannian kernel SVC','SVC'),('Mean Field Classifier','MeanField'),
                    ('Nearest Convex Hull on SPD','NearestConvexHull')]:
        add(key,'riemann','pyriemann.classification.'+cls,{'n_neighbors':3} if cls=='KNearestNeighbor' else {},'cov')
    extras=[
        ('MultiRocket–Hydra','convolution_based','MultiRocketHydraClassifier',{'n_kernels':8,'n_groups':16}),
        ('cBOSS','dictionary_based','ContractableBOSS',{'n_parameter_samples':16,'max_ensemble_size':5}),
        ('MrSEQL','dictionary_based','MrSEQLClassifier',{}),('MrSQM','dictionary_based','MrSQMClassifier',{}),
        ('REDCOMETS','dictionary_based','REDCOMETS',{}),('WEASEL','dictionary_based','WEASEL',{}),
        ('WEASEL 2.0','dictionary_based','WEASEL_V2',{}),
        ('Elastic Ensemble','distance_based','ElasticEnsemble',{'proportion_of_param_options':.1}),
        ('Proximity Forest','distance_based','ProximityForest',{'n_trees':16}),
        ('Proximity Tree','distance_based','ProximityTree',{}),
        ('FreshPRINCE','feature_based','FreshPRINCEClassifier',{'n_estimators':32}),
        ('Signature Classifier','feature_based','SignatureClassifier',{}),
        ('TDMVDC Classifier','feature_based','TDMVDCClassifier',{}),
        ('HIVE-COTE 1','hybrid','HIVECOTEV1',{'stc_params':{'n_shapelet_samples':256,'max_shapelets':32},'tsf_params':{'n_estimators':16},'rise_params':{'n_estimators':16},'cboss_params':{'n_parameter_samples':16,'max_ensemble_size':5}}),
        ('RIST','hybrid','RISTClassifier',{'n_intervals':4,'n_shapelets':8}),
        ('QUANT','interval_based','QUANTClassifier',{}),('RISE','interval_based','RandomIntervalSpectralEnsembleClassifier',{'n_estimators':32}),
        ('RSTSF','interval_based','RSTSF',{'n_estimators':32}),
        ('STSF','interval_based','SupervisedTimeSeriesForest',{'n_estimators':32}),
        ('RDST','shapelet_based','RDSTClassifier',{'max_shapelets':128}),
        ('SAST','shapelet_based','SASTClassifier',{'length_list':[5,10,20],'nb_inst_per_class':2}),
        ('RSAST','shapelet_based','RSASTClassifier',{'n_random_points':5,'nb_inst_per_class':2}),
        ('Shapelet Transform Classifier','shapelet_based','ShapeletTransformClassifier',{'n_shapelet_samples':256,'max_shapelets':32}),
        ('Rotation Forest','sklearn','RotationForestClassifier',{'n_estimators':32}),
        ('TEASER','early_classification','TEASER',{'classification_points':[25,50,75,100]})]
    for key,folder,cls,kw in extras:
        ae(key,folder,cls,**kw)
        if key=='Rotation Forest':specs[byname[key]['id']]['view']='strict'
    specs[byname['TDMVDC Classifier']['id']].update(view='env_unscaled',adaptation='公式TDMVDCの特徴選択・分類を使用。入力は標準化前の20ms包絡。TSFreshは試行ごとに独立抽出してcacheし、欠損補完は学習側のみ。時間短縮のための適用構成。')
    specs[byname['TEASER']['id']]['params']['base_estimator']='TimeSeriesForest16'
    specs[byname['TEASER']['id']]['adaptation']='公式TEASER＋16木のTimeSeriesForest。25/50/75/100点で判定。全100点を渡した最終分類を採点するオフライン比較であり、非因果フィルタを含むため実時間の早期認識性能ではない。'
    for name,dist in [('ADTW','adtw'),('ERP','erp'),('EDR','edr'),('LCSS','lcss'),
                      ('MSM','msm'),('SBD','sbd'),('ShapeDTW','shape_dtw'),('TWE','twe'),
                      ('WDTW','wdtw'),('WDDTW','wddtw')]:
        ae(name+'＋kNN','distance_based','KNeighborsTimeSeriesClassifier',distance=dist,n_neighbors=3)
    for name,cls,kw in [
        ('Perceptron','sklearn.linear_model.Perceptron',{'max_iter':1000}),
        ('Passive-Aggressive classifier','sklearn.linear_model.PassiveAggressiveClassifier',{'max_iter':1000}),
        ('Radius Neighbors classifier','sklearn.neighbors.RadiusNeighborsClassifier',{'radius':4,'outlier_label':'most_frequent'}),
        ('Relevance Vector Machine','sklearn_rvm.EMRVC',{'kernel':'rbf','gamma':'scale','max_iter':200}),
        ('Explainable Boosting Machine','interpret.glassbox.ExplainableBoostingClassifier',{'max_rounds':100,'outer_bags':4,'interactions':0}),
        ('Bagging classifier','sklearn.ensemble.BaggingClassifier',{'n_estimators':32}),
        ('Balanced Bagging','imblearn.ensemble.BalancedBaggingClassifier',{'n_estimators':32}),
        ('Balanced Random Forest','imblearn.ensemble.BalancedRandomForestClassifier',{'n_estimators':64}),
        ('RUSBoost','imblearn.ensemble.RUSBoostClassifier',{'n_estimators':32}),
        ('EasyEnsemble','imblearn.ensemble.EasyEnsembleClassifier',{'n_estimators':10}),
        ('Label Propagation','sklearn.semi_supervised.LabelPropagation',{'kernel':'rbf','gamma':.1,'max_iter':1000}),
        ('Label Spreading','sklearn.semi_supervised.LabelSpreading',{'kernel':'rbf','gamma':.1,'max_iter':1000})]:sk(name,cls,**kw)
    for name,kind in [('NCA＋kNN','nca'),('Kernel Density Bayes classifier','kde'),('RBF Network','rbfnet'),
                      ('Extreme Learning Machine','elm'),('Soft Voting ensemble','voting'),
                      ('Stacking classifier','stacking'),('Self-training＋基底分類器','selftraining')]:add(name,kind)
    for name,cls,kw in [('LITE／LITETime','LITETimeClassifier',{'use_litemv':False,'n_classifiers':1,'n_filters':8}),
                        ('LITEMV／LITEMVTime','LITETimeClassifier',{'use_litemv':True,'n_classifiers':1,'n_filters':8}),
                        ('Disjoint CNN','DisjointCNNClassifier',{'n_filters':16,'hidden_fc_units':32})]:
        ae(name,'deep_learning',cls,n_epochs=40,batch_size=64,**kw)
        specs[byname[name]['id']]['kind']='aeon_deep'
    tsai=[('LSTM-FCN','tsai.models.RNN_FCN.LSTM_FCN'),('GRU-FCN','tsai.models.RNN_FCN.GRU_FCN'),
          ('MLSTM-FCN','tsai.models.RNN_FCN.MLSTM_FCN'),('mWDN','tsai.models.mWDN.mWDN'),
          ('XceptionTime','tsai.models.XceptionTime.XceptionTime'),('ResCNN','tsai.models.ResCNN.ResCNN'),
          ('Omni-Scale CNN','tsai.models.OmniScaleCNN.OmniScaleCNN'),('TST（Zerveas）','tsai.models.TST.TST'),
          ('TSiT','tsai.models.TSiTPlus.TSiTPlus'),('XCM','tsai.models.XCM.XCM'),('gMLP','tsai.models.gMLP.gMLP'),
          ('TSPerceiver','tsai.models.TSPerceiver.TSPerceiver'),('TSSequencerPlus','tsai.models.TSSequencerPlus.TSSequencerPlus'),
          ('PatchTST＋分類ヘッド','tsai.models.PatchTST.PatchTST'),
          ('LSTM＋Attention','tsai.models.RNNAttention.LSTMAttention'),('GRU＋Attention','tsai.models.RNNAttention.GRUAttention')]
    for name,cls in tsai:add(name,'tsai',cls,{'epochs':40},'env','公式実装。分類用の設定で40epoch固定・1 seed。')
    specs[byname['TSPerceiver']['id']]['params']['architecture']={'n_latents':32,'d_latent':32,'self_n_heads':4}
    specs[byname['XceptionTime']['id']]['params']['architecture']={'nf':8}
    add('Echo State Network＋readout','esn',view='env')
    for name,cls in [('Tabular ResNet','pytabkit.Resnet_RTDL_D_Classifier'),('RealMLP','pytabkit.RealMLP_TD_Classifier'),
                     ('MLP-PLR','pytabkit.MLP_PLR_D_Classifier'),('FT-Transformer','pytabkit.FTT_D_Classifier'),
                     ('TabM','pytabkit.TabM_D_Classifier'),('TabR','pytabkit.TabR_S_D_Classifier')]:
        epoch_key='n_epochs' if name in ['RealMLP','TabM','TabR'] else 'max_epochs'
        add(name,'pytabkit',cls,{epoch_key:40,'device':'cpu','n_threads':1,'verbosity':0},note='公式実装の40epoch。各outer学習内だけから検証集合を確保。')
    add('TabNet','tabnet',params={'max_epochs':40,'batch_size':32,'virtual_batch_size':16})
    add('TabICL／TabICLv2','tabicl',params={'device':'cpu','n_estimators':4,'model_path':str(ROOT/'.benchmark-model-cache/tabicl-classifier-v2-20260212.ckpt'),'allow_auto_download':False})
    for name,cls in [('AutoInt','AutoIntClassifier'),('NODE','NODEClassifier'),('ModernNCA','ModernNCAClassifier'),
                     ('SAINT','SAINTClassifier'),('TabTransformer','TabTransformerClassifier'),('MLP＋TANGOS','TangosClassifier'),
                     ('Trompt','TromptClassifier'),('Mambular','MambularClassifier'),('MambaTab','MambaTabClassifier'),
                     ('MambAttention','MambAttentionClassifier'),('ENODE','ENODEClassifier'),('NDTF','NDTFClassifier'),
                     ('TabulaRNN','TabulaRNNClassifier')]:
        add(name,'mambular','mambular.models.'+cls,{'max_epochs':40,'config_caps':{'d_model':16,'d_state':16,'n_layers':2,'num_layers':2,'layer_dim':32,'depth':4}},note='公式実装を小型化。モデル幅・層数の上限はconfig_caps参照。依存関係を隔離、40epoch上限、outer学習集合内の検証のみ。')
    specs[byname['TabTransformer']['id']]['adaptation']+=' 数値特徴は学習側の4分位でカテゴリ化する適用構成。'
    specs[byname['NDTF']['id']]['adaptation']+=' 公式実装の多クラス出力で不正だった行列積を、木の軸での加重和へ修正。'
    specs[byname['NDTF']['id']]['params']['config_caps'].update(min_depth=2,max_depth=4,n_ensembles=4)
    specs[byname['NDTF']['id']]['params']['numerical_preprocessing']='standardization'
    specs[byname['NDTF']['id']]['adaptation']+=' 計算量制限のためPLE展開を使わず、16数値特徴を標準化して入力する。'
    for name,arch in [('GCN＋時間encoder','gcn'),('GAT＋時間encoder','gat'),('GraphSAGE＋時間encoder','sage'),('GIN＋時間encoder','gin')]:
        add(name,'torch_custom',arch,{'epochs':60,'width':32},'env','各chの時間CNN→4ch完全グラフ→2層GNN→平均集約。転用構成の固定実装。')
    add('畳み込みSpiking Neural Network','torch_custom','spike',{'epochs':60,'width':32},'wave','snntorchのLeakyニューロンと代理勾配。4chの波形を20区間で入力する小型適用。')
    add('SELU SNN','torch_custom','selu',{'epochs':60,'width':32},'strict','SELU＋AlphaDropoutの2隠れ層。Spiking Neural Networkとは別。')
    add(73,'ts2vec_author',params={'n_iters':200,'hidden_dims':16,'output_dims':32,'depth':3},view='env',
        note='著者実装。外部事前学習なし。各outer学習波形だけで自己教師あり200反復、凍結表現＋Ridge。')
    add('TimesNet','timesnet_author',params={'epochs':40,'d_model':16,'d_ff':32,'e_layers':2},view='env',
        note='公式分類実装の小型適用。40epoch。予測時は各例を単独入力し、周期選択が他のテスト例に依存しない。')
    for name,code in [('DCNv2','dcn2'),('DANets','danets'),('ExcelFormer','excelformer'),('AMFormer','amformer'),
                      ('BiSHop','bishop'),('GRANDE','grande'),('SwitchTab','switchtab'),('KAN＋分類出力','kan')]:
        add(name,'author_tabular',code,{'epochs':40},'strict','著者／TALENTの実装による小型構成。40epoch固定。予測は1例ずつ。具体的な幅・層数は保存コード参照。')
    add('TabCaps','author_tabcaps',params={'epochs':40,'capsule_size':8},note='TALENTの公開実装。小型capsule、40epoch。テスト例を早期停止に使用しない。')
    for key,view in [(75,'moment-small'),('Mantis＋probe','mantis-v1'),('MantisV2＋probe','mantis-v2')]:
        add(key,'frozen_probe',params={'alpha':1,'checkpoint':'official_frozen'},view=view,
            note='公式学習済みencoderを凍結。20ms包絡を512点へ補間し特徴抽出。学習側だけで標準化＋Ridge。fine-tuningなし。')
    add(101,'mrmr_ann',params={'n_selected':12,'hidden_layer_sizes':[16]},
        note='mRMR＋ANNの4ch母音への適用。現行16特徴から学習側のみでMI関連度−平均MI冗長度により12特徴選択。原著のBangla11母音・特徴集合の再現ではない。')
    for key,code in [(71,'speechnet'),(177,'convtran'),(178,'patchmtsc'),(180,'s4'),(181,'s4d'),(182,'dss')]:
        add(key,'author_sequence',code,{'epochs':40,'d_model':16,'n_layers':2},'wave' if key==71 else 'env',
            '公開著者実装を4ch母音分類へ適用。40epoch・1 seed。SSMは幅16・状態16・2層＋平均集約。SpeechNetはch方向kernelを7/7から3/2へ変更、250Hz入力。原論文条件の再現ではない。')
    add(81,'author_sequence','picnn',{'epochs':40,'inception_width':8,'conv_widths':[32,16,16,32,16],'fc':64,'dropout':.25},'mfsc36',
        '原著Figure 3から実装した4ch・小型PICNN適用。ch別1/3/5 Inception→6畳み込み、BN/LeakyReLU・dropout25%、MFSC36×36。原著6chを4ch、filter幅を1/4へ変更。250Hz波形の0–125Hz Mel、ceil pooling、FC64、40epoch。原論文の100語彙・被験者間性能の再現ではない。')
    add(100,'author_sequence','suprahyoid2018',{'epochs':40,'batch_size':32,'l1':.0001,'input_points':640},'wave640',
        '原著Table 1から6畳み込み＋3全結合の構造を実装、kernel5/5/7/7/9/9・幅16/16/32/32/64/64、pool4/4/16・dropout25%、Adam＋L1。原著128ms/640点を2秒/640点へ変更、250Hz波形から補間、40epochに制限、標準化は学習側のみ。電極位置・帯域・舌運動同時推定を再現していない母音適用。')
    for key,code in [(187,'ms4'),(188,'ms4n')]:
        add(key,'author_sequence',code,{'epochs':40,'d_model':16,'d_state':16,'layers':1,'dropout':.1},'env',
            '原著Algorithm 2から実装した小型適用。公式S4DのZOH/FFT・GELU/dropout・GLUを1block使用し、入力投影→SSM→GLU→MS4NのみLayerNorm→平均→2層head。幅/状態16、40epoch。著者MS4コードや論文実験条件そのものの再現ではない。')
    for key,code in [(185,'mamba'),(186,'mamba2')]:
        add(key,'author_sequence',code,{'epochs':40,'d_model':16,'d_state':8,'layers':2,'headdim':8},'env',
            '著者Mamba／Mamba2Simpleの小型分類適用。CUDA fused kernelを、同一著者のselective_scan_ref／SSD minimal・RMSNorm参照式へ置換してCPU実行。幅16・状態8・2層、40epoch・平均集約。')
    add(183,'author_sequence','lssl',{'epochs':40,'d_model':16,'d_state':16,'layers':2},'env',
        '著者LSSLの小型分類適用、40epoch・2層。LegS HiPPO行列を使用し、拡張依存の遷移計算は同じbilinear離散化のtorch.linalg.solveへ置換。A/Bとdtは固定、C/Dと周辺層を学習。')
    add(184,'s5_jax',params={'epochs':40,'d_model':16,'real_state_dim':16,'layers':2},view='env',
        note='著者のS5SSMをJAX CPUで使用。幅16・実状態16・2層、ZOH離散化、GELU＋residual＋LayerNormと平均集約head。40epoch・1 seed。依存を隔離した小型母音分類適用。')
    add(198,'author_ssl','tloss',{'nb_steps':200,'channels':16,'depth':3,'out_channels':32},'env',
        '著者のCausalCNN＋triplet loss実装。outer学習波形だけで200更新、凍結表現＋著者のRBF SVM（C=1）。')
    add(200,'author_ssl','tstcc',{'epochs':40,'final_out_channels':32,'hidden_dim':32,'timesteps':3},'env',
        '著者encoder・TC・NTXentを小型化、outer学習側だけで40epoch。強拡張は全ch共通の区間順シャッフル＋jitter。凍結encoder＋Ridge、fine-tuningなし。')
    add(199,'author_ssl','tnc',{'epochs':40,'window_size':10,'hidden_size':16,'mc_samples':3,'w':.05},'env',
        '著者TNCのADF近傍探索・損失・BiGRUを使用。outer学習側のみで40epoch。10時点の非重複窓表現を試行内平均、凍結表現＋Ridge。著者の描画処理だけを省略。')
    add(203,'author_ssl','timemae',{'epochs':40,'d_model':32,'layers':2,'wave_length':5,'vocab_size':32},'env',
        '著者TimeMAEのmasked token＋momentum表現回帰を使用。outer学習側のみで40epoch、幅32・2層。テストでepoch選択せず、最後の凍結表現＋Ridge。')
    add(208,'author_ssl','timedrl',{'epochs':40,'d_model':32,'layers':2,'patch_len':10,'stride':10},'env',
        '著者TimeDRLのTransformer encoder・patch予測＋stop-gradient cosine loss。4ch結合・CLS表現、40epoch・幅32・2層。outer学習側のみで事前学習、最後の凍結CLS＋Ridge。')
    for key,code,params,note in [
        (201,'catcc',{'epochs_per_stage':40,'support_per_class':2},'著者CA-TCCのSSL40→学習側各class2例でfine-tune40→pseudo-label SupCon40。幅32。最後の凍結encoder＋全outer学習ラベルのRidgeであり、論文の少数ラベル評価ではない。'),
        (202,'tfc',{'epochs':40,'channel_shared':True},'著者TF-CとNTXentLoss_polyを使用。4chを共有encoderで40epoch事前学習。著者Transformerのtensor解釈は維持。probeは試行・ch独立のtime/frequency投影を連結しRidge。'),
        (205,'simmtm',{'epochs':40,'positive_nums':2,'masking_ratio':.5},'著者SimMTM分類実装のcontrastive aggregation＋再構成loss。幅32、40epoch、mask50%・2positive。4ch×100にdecoderの入出力寸法だけを変更、凍結表現＋Ridge。'),
        (206,'timesiam',{'epochs':40,'d_model':32,'e_layers':2,'lineage_tokens':1},'著者TimeSiamのencoder・siamese decoder。各試行の前半50点→後半50点の対のみを学習し、50%のmasked MSE、40epoch。凍結した両半分の平均patch表現を連結＋Ridge。予測課題の原論文条件ではない。'),
        (207,'timesurl',{'n_iters':200,'hidden_dims':16,'output_dims':32,'depth':3},'著者TimesURLのhierarchical contrastive＋再構成、200更新・幅16/32。CUDA固定の乱数mask割当のみCPUへ変更。outer学習側のみで事前学習、凍結full-series表現＋Ridge。')]:
        add(key,'author_ssl_more',code,params,'env',note)
    add(237,'protogate',params={'epochs':40,'hidden_layers':[32],'k':3,'lr':.1,'sorting_tau':16},
        note='TALENTのGatingNet・KNNNet・ProtoGate損失を使用。幅32、40epoch、train-only近傍。標準化も学習側だけ。')
    add(215,'foundation_icl','timee',{'checkpoint':str(ROOT/'.benchmark-model-cache/timee'),'ensemble':True},'env',
        '公式TimEE学習済みモデルをCPUで利用。4変換×ch独立予測を確率平均する公式設定。outer学習側だけをcontextとし、テストは1例ずつ予測。')
    add(252,'foundation_icl','tabdpt',{'checkpoint':str(ROOT/'.benchmark-model-cache/tabdpt1_3.safetensors'),'n_ensembles':4},'strict',
        '公式TabDPT v1.3学習済みモデル、CPU・compileなし、4ensemble。学習側のみcontext・標準化。テストは1例ずつ予測。')
    add(216,'foundation_icl','chorustic',{'checkpoint':str(ROOT/'.benchmark-model-cache/chorustic/ChorusTIC.ckpt'),'n_ensembles':1},'chorustic',
        '公式学習済みRSSC・task-level ICLを使用。signal encoderは各試行を独立に、seed固定で凍結抽出。1 ensemble・augmentationなし、学習側のみcontext、テストは1例ずつ。')
    add(213,'foundation_icl','tict',{'checkpoint':str(ROOT/'.benchmark-model-cache/TiCT_r1d_large.pt'),'n_ensembles':1},'tict',
        '著者TiCT largeの公開学習済み重み。著者の試行・ch内z正規化→4ch連結を凍結ResNetへ入力。凍結embeddingと公式ICL headを使用、全学習context・1 ensemble・テスト1例ずつ。重み取得完了後に実行。')
    for key,code in [(78,'siamese'),(79,'prototypical')]:
        add(key,'metric_torch',code,{'epochs':40,'embedding_dim':16,'support_per_class':3},'env',
            '同一人・既知5クラスでの距離学習への適用。幅16/32の時間CNN、40epoch。Siameseはmargin1のcontrastive loss、ProtoNetは学習側内で各class3例のsupport。学習全体の平均prototypeで分類。未知class・被験者間few-shot性能の検証ではない。')
    add(233,'author_multistage','ptarl',{'epochs_per_stage':40,'n_clusters':5,'d_layers':[32,32]},
        note='TALENTのPTaRL・run_one_epoch・generate_topicを使用。学習側のみでMLP40epoch→5topicのKMeans→OT/多様性/正則化込み40epoch。各幅32、外側テストによるepoch選択なし。')
    add(223,'author_multistage','grownet',{'stages':4,'epochs_per_stage':10,'correct_epochs':2,'hidden_dim':32,'boost_rate':.1},
        note='著者のMLP_2HLを使うone-vs-restの二値GrowNet適用。4stage×10更新＋各後段2回のjoint BCE補正、幅32。logistic Newton残差のmarginを±15へ数値制限。元の多クラス実装の精度を再現した意味ではない。')
    for key,code in [(190,'odernn'),(191,'latentode'),(192,'cde')]:
        add(key,'differential',code,{'epochs':40,'hidden_dim':16},'env',
            '4ch母音分類への小型適用、40epoch・1 seed。ODE-RNNは著者の逆向きODE-GRU encoder＋CE。Latent ODEは著者モデルでCE＋再構成MSE＋0.01KL、予測は事後平均。CDEはtorchcdeの時間ch付き線形補間・幅16・RK4刻み1、CE。原論文条件の再現ではない。')
    add(83,'paper_kdessi',params={'teacher_count':4,'teacher_epochs':40,'student_epochs':40,'width':16,'residual_blocks':14,'kernel_size':3,'temperature':10,'alpha':.5},view='env',
        note='原著Figure 4・式4からの小型適用。29畳み込み(入力1＋2conv×14残差block)、幅16/kernel3固定・平均pool。4教師を独立40epoch→等重みsoft voting→学生40epoch、T10/alpha0.5、投票確率を再softmaxする原著式を使用。4ch/20ms包絡へ変更、外部事前学習なし。著者URLは404のため著者コード再現ではなく、原著の層幅・前処理・26語彙性能を再現していない。')
    for key,conformal in [(61,False),(110,True)]:
        add(key,'xception_bilstm',params={'epochs':40,'hidden_size':32,'layers':3,'conformal':conformal,'calibration_fraction':.3 if conformal else 0},view='xception1000raw' if conformal else 'xception1000',
            note='原著のXception1000出力→3層BiLSTM＋2隠れdenseを4ch母音へ小型適用。公式ImageNet重み凍結、ch別STFTを個別min-max灰色RGB299×299へ変更、chを系列軸・hidden32、40epoch。原著の6ch・STFT/前処理・語彙設定とは異なる。'+(' outer学習側を層化70:30に分け後者だけでsplit conformal(1−p_true,alpha0.1)。被覆率と集合サイズも保存。少数・固定順のため保証とはしない。' if conformal else ''))
    add(253,'tabstar_author',params={'max_epochs':12,'patience':3,'lora_r':8,'lora_batch':16,'global_batch':16,'inner_validation_fraction':.2},
        note='公式TabSTAR学習済み重み＋e5-small-v2、CPU LoRA rank8、最大12epoch・内側検証patience3。outer学習側の層化20%を検証に使用し、公式paper-version設定でcheckpoint平均なし。16数値特徴を公式verbalizerへ入力、外部へのデータ送信なし。')
    add(204,'paper_timae',params={'updates':200,'batch_size':16,'mask_ratio':.75,'encoder_dim':32,'decoder_dim':16,'layers':2,'probe':'SVC_C1'},view='env',
        note='原著Appendix A.1からの小型実装。kernel3 Conv→固定sin/cos位置→75%random mask→可視tokenのみ2層pre-norm encoder→mask token復元→2層decoder、欠損点MSE。幅32/16、200更新・batch16・Adam/cosine。outer学習側のみSSL、凍結全時点max表現＋学習側標準化/RBF SVC(C1)。著者コードや原著300mask sampling等の完全再現ではない。')
    for r in rows:
        if r['id'] in specs:continue
        if r['evidence_tier']=='複合センサ等':
            status,why='incompatible_data','必要なEEG・画像・振動等が収録されていない。筋電単独に置換した結果を元モデルの精度とはしない。'
        elif r['id'] in ['SL063','SL064','SL065','SL066','SL067','SL068','SL069','SL070','SL072'] or r['category']=='筋電専用研究' and any(w in r['task'] for w in ['音声','文字','語彙認識','音節','フレーズ']):
            status,why='incompatible_task','現在は5母音ラベルのみ。対応する連続文字列・音素境界・音声目標等がなく、元の認識／合成課題を検証できない。'
        elif r['id'] in ['SL078','SL079','SL080'] or r['name'] in ['ICDAN（CDAN＋MMD）','MDWM transfer classifier']:
            status,why='incompatible_data','必要な複数被験者・複数ドメイン・メタ学習用課題がない。'
        elif r['category'] in ['自己教師あり・事前学習','分類向け基盤モデル'] or r['id'] in ['SL073','SL074','SL075']:
            status,why='not_run_pretraining','事前学習器・checkpoint・対象入力への適合を未構築。一般分類器の精度を代用しない。'
        else:
            status,why='not_implemented','当該の定義・著者実装をこの4chデータへ接続していない。類似モデルの成績を代用しない。'
        specs[r['id']]=dict(id=r['id'],name=r['name'],kind='unavailable',status=status,reason=why,
                           source_urls=r['source_urls'])
    specs['SL235'].update(status='not_run_pretraining',reason='TALENTの公式コードを確認。回帰のcheckpointのみ配布され、分類のmeta-trained checkpointは同梱されていないと明記されている。回帰器を分類器の精度として流用しない。')
    specs['SL214'].update(reason='著者リポジトリの公開ソースは取得済み。READMEで必要とされるTSEncoder_orion_icl_full.ptとhparams JSONが公開アーカイブに含まれておらず、この作業では取得できていない。')
    specs['SL234'].update(status='not_run_pretraining',reason='著者指定の公開checkpointは5,094,131,890 bytes。公式ダウンロードを試行したが時間上限で未完了。部分ファイルを別保存し、未取得の重みで精度を算出していない。')
    for key in [82,89]:
        specs[f'SL{key:03}'].update(status='incompatible_data',reason='原著は64ch高密度電極の空間配置を使用。現在の4chでは元の8×8配置・異常動作検証用記録を再現できない。架空の電極を補間した精度を元モデルの結果としない。' if key==89 else '原著本文を再確認。64chを8×8へ再配置し、10特徴×75フレームの3D patchを使う。今回の4chにはその空間情報がなく、汎用Transformerの点数を代用しない。')
    specs['SL212'].update(reason='原著本文でROCKET1000 kernel/group＋TabPFN v2.5の構成を確認。手元のv2重みとは異なり、v2.5 checkpointを未取得・未接続。ROCKET単独やTabPFN v2の成績を元構成の結果としない。')
    specs['SL211'].update(reason='原著本文で合成コーパス事前学習・raw/instance-normalizedの2専門教師からの蒸留を確認。TS2Vec-FMの凍結checkpointをこの作業では取得できていない。通常TS2Vecとは別項目。')
    specs['SL102'].update(reason='共通潜在制御変数を含む観測密度と最尤学習の著者実装を未取得。固定した当該HMMの実装は未構築。通常のGaussianHMMは別構成なので、その点数を代用しない。')
    specs['SL109'].update(reason='出版社の公開要旨・本文抜粋でXception＋CNN/BiLSTM ensembleを確認。専用の結合方法と学習設定を固定した実装を未構築。SL061の単一BiLSTMとは別項目で、精度を流用しない。')
    specs['SL286'].update(reason='NASAの公開原著本文を確認。near_sym_a 5/7＋Q-shift14/14の複素dual-tree wavelet、エネルギー領域の係数平均、trust-region SCGを使う。領域分割・専用Matlab学習スクリプトを未取得で当該構成は未実装。Morlet CWT＋Adam MLPとは別物として未評価。')
    for key in [98,115,*range(274,284)]:
        specs[f'SL{key:03}'].update(status='incompatible_task',reason='元の課題は単語列・連続音素列・音声認識。今回の孤立5母音には、その連続ラベル・語彙・音声目標がない。分類headへの別設計を元システムの精度として数えない。')
    return specs


if __name__=='__main__':
    import collections
    r=registry()
    print(json.dumps(dict(total=len(r),kinds=dict(collections.Counter(s['kind'] for s in r.values()))),ensure_ascii=False))
