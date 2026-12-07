import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

D2 = [[1.6014849900787302, 3.3794510002247407], [1.5955496849051225, 3.532457318171052], [2.0411630870569617, 3.0930334401975967], [2.4779317207147966, 4.311370885398939], [2.7048116704392706, 8.691656694517425], [2.9068448034075636, 9.496511588966365], [2.897941845647152, 10.151136273455815], [3.106899501317986, 10.539046068950848], [3.0950288909707724, 11.531591538714608], [3.6922253321152394, 16.161030704048468], [4.249794882835912, 20.39136291551216], [4.471612366382897, 19.203819802542583], [4.234956619901894, 22.81950339443032], [4.442925058043794, 23.869875996745428], [4.056722896894439, 26.117891341719712], [4.4855196010543885, 25.92273270421753], [4.807364433556587, 25.729032335045417], [3.9854410455447384, 29.893036511231536], [4.447929334954875, 34.471428689940446], [4.834131496104229, 31.504408893269893], [5.216376787137844, 29.669669157412432], [5.258971330148442, 32.221319586873264], [5.183732608683004, 38.00183432607048], [5.65314542079568, 41.58076815521248], [5.9878500811740265, 37.43603996868941], [5.994832793142978, 53.25794009369194], [6.756355722623405, 48.310228089525445], [7.1811955566676176, 49.40957006560034], [7.705073522138106, 53.65889114863866], [7.042588724083957, 62.81243108406988], [7.415931057357159, 63.2853128827767], [7.6813323014436765, 64.24178351813552], [7.082215614507748, 69.7667043938517], [7.123820939989409, 76.33718771211642], [7.668472473567525, 70.82113236518973], [8.307216050927245, 72.43272988151547], [7.708099363991319, 78.66208840009587], [8.239891069693286, 80.45211380721437], [7.695239536115168, 86.71829873983438], [8.22802045934607, 88.02892679103105], [9.08759230272384, 85.4271841139537], [8.594438269916731, 93.47253888631597], [6.986203324934683, 96.31930828504623], [7.352621135505344, 102.32929922807536], [8.130029734715134, 123.9747763028944], [8.464734395093481, 111.3439609062362], [8.424176476407162, 152.5222956539018], [9.259017881561569, 179.1980722375334], [9.793777239850336, 179.1980722375334], [10.20377881096053, 205.746915604784], [10.378113853118652, 279.68338463090777], [10.732602864075695, 215.44346900318823], [10.37508801126544, 189.08917484896403], [10.86626360901468, 175.11902611404565], [11.034605156732788, 164.6897865482869], [10.722652499519938, 153.6974515935271], [10.890004829709111, 145.65766155244572], [11.006848876656212, 134.89628825916532], [10.449279325935539, 106.33265716371604], [10.269067167870215, 123.9747763028944], [9.89770326965488, 121.15276586285876], [9.47780952325534, 113.93749492813367], [9.212408279168825, 112.2018454301963], [10.417624365009628, 135.93563908785256], [15.362315467288903, 389.04514499428046], [15.83766358457519, 407.38027780411267], [15.401884168446289, 286.19804755017054], [15.828702437548372, 288.4031503126605], [34.65036979278801, 670.9137099554113], [34.67312179595352, 562.3413251903489], [36.949835033429736, 670.9137099554113], [37.08745264848446, 528.8510041882378]]
D5 = [[1.5559311055295424, 7.409793315402448, 'end wall'], [1.5959668000041345, 7.74812602319856, 'end wall'], [1.7102511361248065, 8.153749046051331, 'end wall'], [1.73550601052229, 6.907727231514689, 'end wall'], [2.981453343945204, 38.413823326051535, 'end wall'], [3.0399392229216406, 40.16780650877931, 'end wall'], [3.0628684438104883, 42.81332398719393, 'end wall'], [3.012444830330656, 45.9250736542049, 'end wall'], [3.1276249737287287, 48.94977416960702, 'end wall'], [3.2747785461047885, 48.638548884146665, 'end wall'], [3.440830206621394, 48.638548884146665, 'end wall'], [3.815673871024424, 196.620505749322, 'end wall'], [4.223369544619816, 201.70150618524684, 'end wall'], [4.428561092333612, 208.237795164394, 'end wall'], [4.433126264035749, 170.878325914151, 'end wall'], [4.2378747316884935, 146.62397399570463, 'end wall'], [5.670012162306497, 291.9940226722281, 'end wall'], [5.837769302062768, 389.0699604546937, 'end wall'], [6.8353368407633655, 515.1234934032426, 'end wall'], [7.143167229991628, 474.133101997308, 'end wall'], [2.571604287471446, 27.9243697231575, 'side wall'], [2.702099289900462, 28.46384913004274, 'side wall'], [2.755658228851196, 27.746825085090776, 'side wall'], [2.783066486127046, 31.52208664491289, 'side wall'], [4.013423327510586, 107.95456138599566, 'side wall'], [4.18627967792283, 91.45739698886142, 'side wall'], [4.424702230215579, 116.54187324042732, 'side wall'], [4.699129344234619, 146.62397399570463, 'side wall'], [4.816996909464892, 162.3776739188721, 'side wall'], [4.939877550036004, 148.50639385726174, 'side wall'], [5.184208984946992, 158.28726801377923, 'side wall'], [5.192271250443596, 177.54460466292085, 'side wall'], [5.259267298555339, 209.57025406233632, 'side wall'], [5.412691521873201, 227.68830299178012, 'side wall'], [5.655679245868089, 238.08459838163705, 'side wall'], [4.952332716604476, 230.61146059088185, 'side wall'], [8.602178878931646, 1384.4403173425592, 'side wall'], [8.83164335845039, 1552.872267658293, 'side wall'], [9.005395516140034, 1332.4586472492151, 'side wall'], [9.691997340141468, 1832.9807108324355, 'side wall']]

st.set_page_config(page_title="Nagamatsu | Pressure Atlas", page_icon="📈", layout="centered")
st.markdown("""<style>.block-container{max-width:760px;padding-top:2rem;padding-left:1rem;padding-right:1rem}[data-testid="stMetric"]{border:1px solid #94a3b855;border-radius:16px;padding:16px} @media(max-width:600px){.block-container{padding-top:2rem} h1{font-size:1.8rem!important}}</style>""",unsafe_allow_html=True)

def constrained_fit(x, residual, trend):
    # Optimize log hyperparameters; derivative of the full log-pressure trend.
    scale = residual.std()
    z = (residual - residual.mean()) / scale
    grid = np.linspace(x.min(), x.max(), 1000)
    D = (x[:, None] - x)**2
    G = grid[:, None] - x
    bounds = np.log([[.001, 10000], [.1, 500], [1e-5, 10]])
    def evaluate(theta, points=None):
        a, ell, noise = np.exp(theta)
        K = a*np.exp(-D/(2*ell**2)) + (noise+1e-10)*np.eye(len(x))
        c = cho_factor(K)
        w = cho_solve(c, z)
        loss = .5*z@w + np.log(np.diag(c[0])).sum() + len(x)/2*np.log(2*np.pi)
        m = grid if points is None else points
        delta = G if points is None else m[:, None]-x
        derivative = trend[0]/(m*np.log(10)) + scale*((-delta/ell**2)*a*np.exp(-delta**2/(2*ell**2)))@w
        return loss, derivative
    starts = [[100,100,.747],[1,2,.1],[100,50,.5],[10,10,.5],[1000,100,.5],[.01,1,1],[10,3,.3],[1,20,1]]
    best = None
    for start in starts:
        q = minimize(lambda h:evaluate(h)[0], np.log(start), method='SLSQP', bounds=bounds,
                     constraints=[{'type':'ineq','fun':lambda h:evaluate(h)[1]-1e-6}],
                     options={'maxiter':250,'ftol':1e-9})
        if q.success and np.isfinite(q.fun) and evaluate(q.x, np.linspace(x.min(),x.max(),10001))[1].min() >= 0:
            if best is None or q.fun < best.fun: best = q
    if best is None:
        raise RuntimeError('Nenhuma solução monotônica convergente encontrada.')
    a, ell, noise = np.exp(best.x)
    k = ConstantKernel(a, 'fixed')*RBF(ell, 'fixed')+WhiteKernel(noise, 'fixed')
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, optimizer=None)
    return gp.fit(x[:,None], residual)

@st.cache_resource
def models():
    d2=pd.DataFrame(D2,columns=['Ms','ratio']); d2['group']='Experimental'
    d5=pd.DataFrame(D5,columns=['Ms','ratio','group'])
    result=[]
    for d in (d2,d5):
        x=d.Ms.to_numpy(); y=np.log10(d.ratio.to_numpy())
        # Empirical power-law trend; GP learns residuals in log space.
        trend=np.polyfit(np.log10(x),y,1)
        residual=y-np.polyval(trend,np.log10(x))
        if d is d2:
            gp=constrained_fit(x,residual,trend)
        else:
            k=ConstantKernel(1,(.001,100))*RBF(2,(.2,50))+WhiteKernel(.1,(1e-5,10))
            gp=GaussianProcessRegressor(kernel=k,normalize_y=True,n_restarts_optimizer=20,random_state=1)
            gp.fit(x[:,None],residual)
        result.append((d,gp,trend))
    return result

def predict(gp,trend,m):
    m=np.atleast_1d(m).astype(float)
    mu,s=gp.predict(m[:,None],return_std=True)
    mu+=np.polyval(trend,np.log10(m))
    return 10**mu,10**(mu-s),10**(mu+s)

def chart(d,gp,trend,ms,region):
    xmin,xmax=d.Ms.min(),d.Ms.max()
    m=np.unique(np.r_[np.linspace(min(xmin,ms),max(xmax,ms),600),xmin,xmax,ms]); p,lo,hi=predict(gp,trend,m)
    f=go.Figure()
    f.add_scatter(x=m,y=lo,mode='lines',line=dict(width=0),showlegend=False,hoverinfo='skip')
    f.add_scatter(x=m,y=hi,mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(14,116,144,.16)',name='Faixa nominal 68,27% (±1σ)')
    inside=(m>=xmin)&(m<=xmax)
    f.add_scatter(x=m[inside],y=p[inside],mode='lines',line=dict(color='#0891b2',width=3),name='GPR otimizado')
    for mask in (m<=xmin,m>=xmax):
        if mask.sum()>1:
            f.add_scatter(x=m[mask],y=p[mask],mode='lines',line=dict(color='#0891b2',width=3,dash='dash'),name='Extrapolação')
    for i,(g,dd) in enumerate(d.groupby('group')):
        f.add_scatter(x=dd.Ms,y=dd.ratio,mode='markers',marker=dict(symbol='circle-open' if i==0 else 'triangle-up-open',size=7,color=['#64748b','#d97706'][i]),name=g)
    f.add_vline(x=ms,line_dash='dash',line_color='#d97706',line_width=2)
    if region==2: f.add_vrect(x0=16,x1=34.65,fillcolor='gray',opacity=.08,line_width=0)
    q,l,h=predict(gp,trend,ms)
    f.add_scatter(x=[ms],y=q,mode='markers',marker=dict(size=10,color='#d97706'),name='Mach selecionado',error_y=dict(type='data',symmetric=False,array=h-q,arrayminus=q-l))
    f.update_layout(height=270,autosize=True,margin=dict(l=45,r=12,t=8,b=65),legend=dict(orientation='h',y=-.32,font=dict(size=9)),xaxis_title='Mach incidente · Mₛ',yaxis_title=f'P{region}/P1',yaxis_type='log',hovermode='closest',xaxis=dict(range=[0,max(10 if region==5 else 40,ms+0.5)]))
    return f

pairs=models()
st.caption('AEROTHERMODYNAMICS  /  FIG. 3.25–3.26')
st.title('Nagamatsu · Pressure Atlas')
st.caption('Choque incidente e refletido · GPR otimizado · v7.0')
calc_tab, theory_tab = st.tabs(['Calculadora','Fundamentação teórica'])
with calc_tab:
    p1_bar=st.number_input('P₁ absoluta (bar)',min_value=0.1,value=3.0,step=0.1,format='%.1f')
    ms=st.number_input('Mach incidente Mₛ',min_value=1.0,max_value=40.0,value=4.0,step=.1)
    st.caption('Domínio experimental comum: 1,60–9,69. Extrapolação permitida entre Mach 1 e 40.')
    for (d,gp,trend),region in zip(pairs,[2,5]):
        st.subheader(f'P{region} · '+('Choque incidente' if region==2 else 'Choque refletido'))
        p,l,h=[float(v[0]) for v in predict(gp,trend,ms)]
        st.metric('Pressão absoluta (bar)',f'{p*p1_bar:.0f}')
        st.write(f'**Faixa nominal 68,27% (±1σ):** {l*p1_bar:.0f} – {h*p1_bar:.0f} bar')
        st.caption(f'Razão: {p:.3f} | {l:.3f}–{h:.3f}')
        if not d.Ms.min()<=ms<=d.Ms.max():
            st.caption(f'⚠ Extrapolação: fora do domínio experimental ({d.Ms.min():.2f}–{d.Ms.max():.2f}). Estimativa não validada.')
        if region==2 and 16<ms<34.65: st.warning('Lacuna experimental: previsão dependente da tendência, não validada.')
        if not d.Ms.min()<=ms<=d.Ms.max():
            grid=np.linspace(min(ms,d.Ms.min()),max(ms,d.Ms.max()),10001)
            if np.any(np.diff(predict(gp,trend,grid)[0])<0):
                st.caption('⚠ A curva central apresenta trecho decrescente no domínio ampliado.')
    st.divider()
    for (d,gp,trend),region in zip(pairs,[2,5]):
        st.subheader(f'P{region}/P1 · Figura 3.{25 if region==2 else 26}')
        st.plotly_chart(chart(d,gp,trend,ms,region),use_container_width=True,config={'responsive':True,'displaylogo':False,'staticPlot':True,'displayModeBar':False,'scrollZoom':False})
        with st.expander('Modelo e dados'):
            st.code(str(gp.kernel_)); st.write(f'Tendência log10: {trend[0]:.5f} log10(Ms) + {trend[1]:.5f}')
            st.dataframe(d,hide_index=True); st.download_button('Baixar CSV',d.to_csv(index=False),f'P{region}_P1.csv',key=f'csv{region}')
        with st.expander('Fotografia original'):
            path=Path(__file__).parent/f'fig{325 if region==2 else 326}.jpg'
            if path.exists(): st.image(str(path),use_container_width=True)
            else: st.caption('Fotografia disponível no pacote completo.')
    st.info('Dados digitalizados aproximadamente. Extremos de oscilação tratados como independentes; grupos de P5 combinados. P2: otimização SLSQP com restrição de monotonicidade da curva central, verificada em malha finita. Intervalos de ±1σ no espaço logarítmico, condicionais à tendência ajustada e P1 conhecida: não incluem incerteza da tendência, digitalização ou erro estrutural. Não são limites operacionais.')

with theory_tab:
    st.header('Fundamentação teórica')
    st.markdown('### 1. Dados e transformação\nOs pontos das figuras 3.25 e 3.26 de Nagamatsu foram digitalizados aproximadamente. A variável de entrada é o Mach incidente; a resposta é o logaritmo decimal da razão de pressão. Ajustamos uma tendência empírica por mínimos quadrados e modelamos seus resíduos por um processo gaussiano (GP).')
    st.latex(r'y=\log_{10}(P_i/P_1),\quad m(x)=A+B\log_{10}x')
    st.latex(r'r=y-m(x),\quad z=(r-\bar r)/s_r')
    st.markdown('### 2. Processo gaussiano e kernel\nO GP define uma distribuição de funções correlacionadas. O RBF controla a correlação entre valores de Mach; a amplitude controla a variância do sinal e o WhiteKernel representa dispersão independente. Os hiperparâmetros abaixo referem-se aos resíduos normalizados.')
    st.latex(r'K_{ij}=a\exp[-(x_i-x_j)^2/(2\ell^2)]+n\delta_{ij}')
    st.markdown('Aqui a = variância do sinal, ell = comprimento de correlação e n = variância do ruído. A média preditiva combina a tendência e a correção do GP.')
    st.latex(r'\mu(x)=m(x)+\bar r+s_r k_*^T K^{-1}z')
    st.markdown('### 3. Verossimilhança marginal\nIntegramos os valores latentes da função, ponderados por sua distribuição a priori. A distribuição marginal dos resíduos normalizados é gaussiana. Maximizamos sua log-verossimilhança, equilibrando ajuste e complexidade.')
    st.latex(r'\mathcal L=-\tfrac12 z^TK^{-1}z-\tfrac12\ln|K|-\tfrac N2\ln(2\pi)')
    st.markdown('### 4. Otimização com restrição física\nPara P2/P1, usamos SLSQP com oito pontos iniciais, em log dos hiperparâmetros. A função objetivo permanece a mesma; a restrição é aplicada à derivada analítica da média completa, incluindo a tendência. A hipótese física é de crescimento não negativo em condições comparáveis de choque.')
    st.latex(r"\min_\theta -\mathcal L(\theta),\quad \mu'(x)\geq 0")
    st.latex(r"\mu'(x)=\frac{B}{x\ln 10}+s_r\sum_j w_j k(x,x_j)\frac{x_j-x}{\ell^2}")
    st.markdown('Na expressão da derivada, k é somente a componente RBF e w = K⁻¹z. A restrição é imposta em 1.000 pontos com margem de 10⁻⁶ e conferida em 10.001 pontos. Não constitui prova contínua nem garantia de ótimo global. P5 mantém a otimização convencional.')
    for (d,gp,trend),region in zip(pairs,[2,5]):
        st.write(f'**P{region}/P1 — kernel ajustado**')
        st.code(str(gp.kernel_)); st.write(f'LML: {gp.log_marginal_likelihood_value_:.5f}')
    st.markdown('### 5. Predição e limitações\nA curva central é a mediana na escala original. O intervalo nominal de 68,27% inclui o ruído do WhiteKernel e é calculado no espaço logarítmico.')
    st.latex(r'P_i=P_1 10^\mu,\quad [P_1 10^{\mu-\sigma},P_1 10^{\mu+\sigma}]')
    st.markdown('A restrição atua apenas sobre a curva central de P2, não sobre todas as realizações ou limites. A lacuna experimental, a digitalização aproximada, a dependência entre extremos de oscilação e a incerteza da tendência não são plenamente representadas. Os intervalos não são limites operacionais nem possuem cobertura experimental validada.')

    st.markdown('### 6. Extrapolação\nA versão 7 permite estimativas entre Mach 1 e 40, sem alterar o treinamento. A linha tracejada identifica a extrapolação. Longe dos dados, a correção RBF tende a zero e a média retorna à tendência empírica (mais a média dos resíduos). A faixa nominal não contempla toda a incerteza de extrapolação. A restrição de monotonicidade de P2 foi imposta apenas no domínio experimental; a verificação fora dele é diagnóstica, não uma garantia física.')
