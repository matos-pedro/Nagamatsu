"""Nagamatsu Pressure Atlas v11 — independent Gaussian processes for P2 and P5.
All original digitized observations and the fitted parameters are embedded.
Run: streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve

D2 = [[1.6014849900787302, 3.3794510002247407], [1.5955496849051225, 3.532457318171052], [2.0411630870569617, 3.0930334401975967], [2.4779317207147966, 4.311370885398939], [2.7048116704392706, 8.691656694517425], [2.9068448034075636, 9.496511588966365], [2.897941845647152, 10.151136273455815], [3.106899501317986, 10.539046068950848], [3.0950288909707724, 11.531591538714608], [3.6922253321152394, 16.161030704048468], [4.249794882835912, 20.39136291551216], [4.471612366382897, 19.203819802542583], [4.234956619901894, 22.81950339443032], [4.442925058043794, 23.869875996745428], [4.056722896894439, 26.117891341719712], [4.4855196010543885, 25.92273270421753], [4.807364433556587, 25.729032335045417], [3.9854410455447384, 29.893036511231536], [4.447929334954875, 34.471428689940446], [4.834131496104229, 31.504408893269893], [5.216376787137844, 29.669669157412432], [5.258971330148442, 32.221319586873264], [5.183732608683004, 38.00183432607048], [5.65314542079568, 41.58076815521248], [5.9878500811740265, 37.43603996868941], [5.994832793142978, 53.25794009369194], [6.756355722623405, 48.310228089525445], [7.1811955566676176, 49.40957006560034], [7.705073522138106, 53.65889114863866], [7.042588724083957, 62.81243108406988], [7.415931057357159, 63.2853128827767], [7.6813323014436765, 64.24178351813552], [7.082215614507748, 69.7667043938517], [7.123820939989409, 76.33718771211642], [7.668472473567525, 70.82113236518973], [8.307216050927245, 72.43272988151547], [7.708099363991319, 78.66208840009587], [8.239891069693286, 80.45211380721437], [7.695239536115168, 86.71829873983438], [8.22802045934607, 88.02892679103105], [9.08759230272384, 85.4271841139537], [8.594438269916731, 93.47253888631597], [6.986203324934683, 96.31930828504623], [7.352621135505344, 102.32929922807536], [8.130029734715134, 123.9747763028944], [8.464734395093481, 111.3439609062362], [8.424176476407162, 152.5222956539018], [9.259017881561569, 179.1980722375334], [9.793777239850336, 179.1980722375334], [10.20377881096053, 205.746915604784], [10.378113853118652, 279.68338463090777], [10.732602864075695, 215.44346900318823], [10.37508801126544, 189.08917484896403], [10.86626360901468, 175.11902611404565], [11.034605156732788, 164.6897865482869], [10.722652499519938, 153.6974515935271], [10.890004829709111, 145.65766155244572], [11.006848876656212, 134.89628825916532], [10.449279325935539, 106.33265716371604], [10.269067167870215, 123.9747763028944], [9.89770326965488, 121.15276586285876], [9.47780952325534, 113.93749492813367], [9.212408279168825, 112.2018454301963], [10.417624365009628, 135.93563908785256], [15.362315467288903, 389.04514499428046], [15.83766358457519, 407.38027780411267], [15.401884168446289, 286.19804755017054], [15.828702437548372, 288.4031503126605], [34.65036979278801, 670.9137099554113], [34.67312179595352, 562.3413251903489], [36.949835033429736, 670.9137099554113], [37.08745264848446, 528.8510041882378]]
D5 = [[1.5559311055295424, 7.409793315402448, 'end wall'], [1.5959668000041345, 7.74812602319856, 'end wall'], [1.7102511361248065, 8.153749046051331, 'end wall'], [1.73550601052229, 6.907727231514689, 'end wall'], [2.981453343945204, 38.413823326051535, 'end wall'], [3.0399392229216406, 40.16780650877931, 'end wall'], [3.0628684438104883, 42.81332398719393, 'end wall'], [3.012444830330656, 45.9250736542049, 'end wall'], [3.1276249737287287, 48.94977416960702, 'end wall'], [3.2747785461047885, 48.638548884146665, 'end wall'], [3.440830206621394, 48.638548884146665, 'end wall'], [3.815673871024424, 196.620505749322, 'end wall'], [4.223369544619816, 201.70150618524684, 'end wall'], [4.428561092333612, 208.237795164394, 'end wall'], [4.433126264035749, 170.878325914151, 'end wall'], [4.2378747316884935, 146.62397399570463, 'end wall'], [5.670012162306497, 291.9940226722281, 'end wall'], [5.837769302062768, 389.0699604546937, 'end wall'], [6.8353368407633655, 515.1234934032426, 'end wall'], [7.143167229991628, 474.133101997308, 'end wall'], [2.571604287471446, 27.9243697231575, 'side wall'], [2.702099289900462, 28.46384913004274, 'side wall'], [2.755658228851196, 27.746825085090776, 'side wall'], [2.783066486127046, 31.52208664491289, 'side wall'], [4.013423327510586, 107.95456138599566, 'side wall'], [4.18627967792283, 91.45739698886142, 'side wall'], [4.424702230215579, 116.54187324042732, 'side wall'], [4.699129344234619, 146.62397399570463, 'side wall'], [4.816996909464892, 162.3776739188721, 'side wall'], [4.939877550036004, 148.50639385726174, 'side wall'], [5.184208984946992, 158.28726801377923, 'side wall'], [5.192271250443596, 177.54460466292085, 'side wall'], [5.259267298555339, 209.57025406233632, 'side wall'], [5.412691521873201, 227.68830299178012, 'side wall'], [5.655679245868089, 238.08459838163705, 'side wall'], [4.952332716604476, 230.61146059088185, 'side wall'], [8.602178878931646, 1384.4403173425592, 'side wall'], [8.83164335845039, 1552.872267658293, 'side wall'], [9.005395516140034, 1332.4586472492151, 'side wall'], [9.691997340141468, 1832.9807108324355, 'side wall']]

PARAMS = {2: [1.488828731587238, 0.7642629986119355, 0.7125072718491975, -4.644954016176245], 5: [0.9512329989326216, -1.6029154618293713, -5.9342808909095845, -3.1073172842967915, -4.804257744879089]}

def trend(q,m,pressure,mean):
    if mean==0:return np.full(len(m),q[0]),np.ones((len(m),1))
    if mean==1:return q[0]+q[1]*np.log10(m),np.c_[np.ones(len(m)),np.log10(m)]
    a=np.exp(q[0])*m**2
    b=np.exp(q[1])*(m**4 if pressure==5 else np.ones(len(m)))
    s=a+b
    return np.log10(s),np.c_[a/s,b/s]/np.log(10)

def correlation(d,ell,kernel):
    r=d/ell
    if kernel==0:return np.exp(-.5*r*r)
    if kernel==1:
        r=np.sqrt(3)*r
        return (1+r)*np.exp(-r)
    r=np.sqrt(5)*r
    return (1+r+r*r/3)*np.exp(-r)

class PressureGP:
    """Use the estimated trend and covariance, with optional local trend uncertainty."""
    def __init__(self,m,y,q,pressure,mean,kernel):
        self.x=np.log10(np.asarray(m,dtype=float))
        self.y=np.log10(np.asarray(y,dtype=float))
        self.q=np.asarray(q)
        self.pressure,self.mean,self.kernel=pressure,mean,kernel
        self.v,self.ell,self.n=np.exp(self.q[-3:])
        K=self.v*correlation(abs(self.x[:,None]-self.x),self.ell,kernel)+(self.n+1e-9)*np.eye(len(self.x))
        self.L=cho_factor(K)
        mu,J=trend(self.q,10**self.x,pressure,mean)
        self.alpha=cho_solve(self.L,self.y-mu)
        self.KJ=cho_solve(self.L,J)
        self.V=np.linalg.pinv(J.T@self.KJ,hermitian=True,rcond=1e-10)
    def log_predict(self,m,trend_uncertainty=True):
        m=np.atleast_1d(np.asarray(m,dtype=float))
        x=np.log10(m)
        C=self.v*correlation(abs(x[:,None]-self.x),self.ell,self.kernel)
        mu,J=trend(self.q,m,self.pressure,self.mean)
        post_mu=mu+C@self.alpha
        post_var=self.v+self.n-np.sum(C*cho_solve(self.L,C.T).T,axis=1)
        if trend_uncertainty:
            delta=J-C@self.KJ
            post_var+=np.einsum('ij,jk,ik->i',delta,self.V,delta)
        return post_mu,np.sqrt(np.maximum(post_var,1e-12))
    def predict(self,m,trend_uncertainty=True):
        mu,s=self.log_predict(m,trend_uncertainty)
        return 10**mu,10**(mu-s),10**(mu+s)


st.set_page_config(page_title="Nagamatsu | Pressure Atlas", page_icon="📈", layout="wide")
st.markdown("""<style>
.block-container{max-width:1120px;padding:2.1rem 1.3rem 2.6rem}
[data-testid="stMetric"]{border:1px solid #94a3b855;border-radius:16px;padding:16px;background:rgba(14,116,144,.055)}
[data-baseweb="tab"]{font-weight:650;min-height:48px}
[data-testid="stMetricValue"]{font-size:2.2rem}
.atlas-kicker{font-size:.75rem;letter-spacing:.16em;color:#0891b2;font-weight:700}
@media(max-width:600px){.block-container{padding:1.6rem .9rem}h1{font-size:1.8rem!important}[data-testid="stMetricValue"]{font-size:1.8rem}}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def models():
    d2=pd.DataFrame(D2,columns=['Ms','ratio']); d2['group']='Experimental'
    d5=pd.DataFrame(D5,columns=['Ms','ratio','group'])
    result=[]
    for region,d,mean in [(2,d2,0),(5,d5,2)]:
        d=d.sort_values('Ms').reset_index(drop=True)
        gp=PressureGP(d.Ms,d.ratio,PARAMS[region],region,mean,1)
        result.append((d,gp,region))
    return result

def format_bar(p):
    return f'{p:,.0f}'.replace(',','.')

def chart(d,gp,ms,region):
    xmin,xmax=d.Ms.min(),d.Ms.max()
    m=np.unique(np.r_[np.linspace(min(xmin,ms),max(xmax,ms),650),xmin,xmax,ms])
    p,lo,hi=gp.predict(m)
    f=go.Figure()
    f.add_scatter(x=m,y=lo,mode='lines',line=dict(width=0),showlegend=False,hoverinfo='skip')
    f.add_scatter(x=m,y=hi,mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(14,116,144,.16)',name='Faixa ±1σ')
    inside=(m>=xmin)&(m<=xmax)
    f.add_scatter(x=m[inside],y=p[inside],mode='lines',line=dict(color='#0891b2',width=3),name='GP · mediana')
    for mask in (m<=xmin,m>=xmax):
        if mask.sum()>1:
            f.add_scatter(x=m[mask],y=p[mask],mode='lines',line=dict(color='#0891b2',width=3,dash='dash'),name='Extrapolação')
    for i,(g,dd) in enumerate(d.groupby('group')):
        label={'end wall':'Parede de fundo','side wall':'Parede lateral'}.get(g,g)
        f.add_scatter(x=dd.Ms,y=dd.ratio,mode='markers',marker=dict(symbol='circle-open' if i==0 else 'triangle-up-open',size=7,color=['#64748b','#d97706'][i]),name=label)
    if region==2: 
        f.add_vrect(x0=15.83766358457519,x1=34.65036979278801,fillcolor='gray',opacity=.08,line_width=0,layer='below')
    f.add_vline(x=ms,line_dash='dash',line_color='#d97706',line_width=2)
    q,l,h=gp.predict(ms)
    f.add_scatter(x=[ms],y=q,mode='markers',marker=dict(size=10,color='#d97706'),name='Mach selecionado',error_y=dict(type='data',symmetric=False,array=h-q,arrayminus=q-l))
    f.update_layout(height=270,autosize=True,margin=dict(l=48,r=12,t=8,b=72),
                    legend=dict(orientation='h',y=-.28,font=dict(size=9)),
                    xaxis_title='Mach incidente · Mₛ',yaxis_title=f'P{region}/P1',
                    xaxis=dict(fixedrange=True,range=[0,max(10 if region==5 else 40,ms+.5)]),
                    yaxis=dict(type='log',fixedrange=True),hovermode='closest',dragmode=False)
    return f

CONFIG={'responsive':True,'displayModeBar':False,'staticPlot':True,'scrollZoom':False}
pairs=models()
st.markdown('<div class="atlas-kicker">AEROTHERMODYNAMICS / PRESSURE ATLAS</div>',unsafe_allow_html=True)
st.title('Nagamatsu')
st.caption('Choques incidente e refletido · Processos gaussianos · v11')
calc_tab,theory_tab=st.tabs(['Ms','Modelo'])

with calc_tab:
    st.subheader('Estimativa a partir do Mach')
    c1,c2=st.columns(2)
    p1_bar=c1.number_input('P₁ absoluta (bar)',min_value=.1,value=3.,step=.1,format='%.1f',key='p1a')
    ms=c2.number_input('Mach incidente Mₛ',min_value=1.,max_value=40.,value=4.,step=.1,format='%.1f',key='msa')
    for col,(d,gp,region) in zip(st.columns(2),pairs):
        with col:
            p,l,h=[float(v[0]) for v in gp.predict(ms)]
            st.metric(f'P{region} · '+('Incidente' if region==2 else 'Refletido'),f'{format_bar(p*p1_bar)} bar')
            st.caption(f'±1σ: {format_bar(l*p1_bar)} – {format_bar(h*p1_bar)} bar')
            if not d.Ms.min()<=ms<=d.Ms.max():
                st.warning(f'Extrapolação: dados entre Mach {d.Ms.min():.2f} e {d.Ms.max():.2f}. A faixa não mede toda a incerteza fora desse domínio.')
            if region==5 and ms>=12:
                st.warning('Projeção matemática distante dos dados. A tendência Mₛ⁴ não foi validada nesse regime.')
            if region==2 and 15.83766358457519<ms<34.65036979278801:
                st.warning('Lacuna experimental entre Mach 15,84 e 34,65.')
            st.plotly_chart(chart(d,gp,ms,region),use_container_width=True,config=CONFIG,key=f'uni{region}')
            with st.expander(f'Figura 3.{25 if region==2 else 26} · Dados e original'):
                st.caption(f'{len(d)} pontos digitalizados')
                st.dataframe(d.rename(columns={'ratio':f'P{region}/P1','group':'Grupo'}),hide_index=True)
                st.download_button('Baixar CSV',d.to_csv(index=False),f'P{region}_P1.csv',key=f'csv{region}')
                path=Path(__file__).parent/f'fig{325 if region==2 else 326}.jpg'
                if path.exists(): st.image(str(path),use_container_width=True)
    st.caption('Faixas preditivas nominais de 68,27%, calculadas no espaço logarítmico. Não são limites operacionais.')

with theory_tab:
    st.header('Fundamentação do modelo')
    st.markdown('### 1. Dados e escolha do modelo')
    st.write('Dois processos gaussianos independentes, treinados com todos os pontos digitalizados: 72 para P₂/P₁ e 40 para P₅/P₁. A entrada é o Mach incidente e a resposta é a razão de pressões em escala logarítmica:')
    st.latex(r'x=\log_{10}M_s,\qquad y_i=\log_{10}(P_i/P_1)')
    st.write('Para P₂, a média a priori é constante. Para P₅, a média a priori possui dois termos positivos que permitem uma transição de comportamento quadrático para quártico.')
    st.latex(r'm_2(x)=c,\qquad m_5(x)=\log_{10}(A M_s^2+B M_s^4)')
    st.write(f'P₂: c = {PARAMS[2][0]:.5f}. P₅: A = {np.exp(PARAMS[5][0]):.5f}; B = {np.exp(PARAMS[5][1]):.5f}.')
    st.markdown('### 2. Kernel Matérn 3/2')
    st.latex(r'k(x,x\prime)=\sigma_f^2(1+\sqrt{3}r)\exp(-\sqrt{3}r),\quad r=\frac{|x-x\prime|}{\ell}')
    st.latex(r'K_{ij}=k(x_i,x_j)+\sigma_n^2\delta_{ij}')
    st.write('A amplitude σf controla a variabilidade a priori do sinal latente; ℓ determina a escala de correlação em log10(Mach); σn é a dispersão independente em log10 da razão de pressões.')
    rows=[]
    for _,gp,region in pairs:
        rows.append({'Pressão':f'P{region}', 'σf':np.sqrt(gp.v),'ℓ':gp.ell,'σn':np.sqrt(gp.n)})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.markdown('### 3. Otimização e validação')
    st.latex(r'\mathcal{L}=-\tfrac12(y-m)^TK^{-1}(y-m)-\tfrac12\ln|K|-\tfrac N2\ln(2\pi)')
    st.write('Os parâmetros da média e da covariância foram ajustados conjuntamente por máxima verossimilhança marginal, com L-BFGS-B e dois pontos iniciais. Não foi imposta restrição de monotonicidade nesta versão: ambos os perfis selecionados apresentaram crescimento em uma malha de 10.001 pontos entre Mach 1 e 40. Isso é uma verificação numérica, não uma prova física.')
    st.write('A comparação incluiu 9 configurações de GP para P₅ e 12 para P₂ (incluindo uma média saturante), além da v10. Foram feitas 1.000 divisões Monte Carlo com aproximadamente 20% para teste e dois testes retirando os 4 e 8 maiores Mach.')
    st.dataframe(pd.DataFrame([
        {'Modelo':'P₂ v10','RMSE aleatório':.10262,'RMSE 4 maiores':.46368,'RMSE 8 maiores':.41923,'R² médio':.95541,'Cobertura 1σ':.71879},
        {'Modelo':'P₂ v11','RMSE aleatório':.10421,'RMSE 4 maiores':.20214,'RMSE 8 maiores':.18819,'R² médio':.95396,'Cobertura 1σ':.67843},
        {'Modelo':'P₅ v10','RMSE aleatório':.10198,'RMSE 4 maiores':.13993,'RMSE 8 maiores':.11726,'R² médio':.95683,'Cobertura 1σ':.76163},
        {'Modelo':'P₅ v11','RMSE aleatório':.11028,'RMSE 4 maiores':.04572,'RMSE 8 maiores':.08569,'R² médio':.94765,'Cobertura 1σ':.708}
    ]),hide_index=True)
    st.caption('RMSE em log10. Hiperparâmetros da v10 fixados previamente na base completa; comparação de referência, não validação externa.')
    st.markdown('### 4. Predição e incerteza')
    st.latex(r'\mu_*=m_*+k_*^TK^{-1}(y-m)')
    st.write('A variação preditiva inclui o ruído, a incerteza da função latente e uma aproximação local da incerteza dos parâmetros da média.')
    st.latex(r'\sigma_*^2=\sigma_f^2+\sigma_n^2-k_*^TK^{-1}k_*+d_*^T(J^TK^{-1}J)^{-1}d_*')
    st.latex(r'd_*^T=J_*-k_*^TK^{-1}J')
    st.write('J é a matriz de derivadas da média em relação a seus parâmetros. A mediana e os quantis nominais no espaço original são:')
    st.latex(r'P_i=P_1\,10^{\mu_*},\qquad [P_1\,10^{\mu_*-\sigma_*},\ P_1\,10^{\mu_*+\sigma_*}]')
    st.markdown('### 5. Limitações')
    st.write('Os pontos são digitalizados de figuras, sem identificação individual de todos os ensaios. A faixa não inclui incerteza de P₁, Mach, hiperparâmetros, digitalização, dependência entre pontos nem discrepância da forma funcional. A avaliação e a seleção utilizaram os mesmos dados, sem conjunto externo independente. A extrapolação de P₅ muito além de Mach 9,69 é especialmente incerta. Não utilize a previsão como limite de segurança ou de operação.')
