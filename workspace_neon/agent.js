// NEON VANGUARD — Scratch Residual Actor-Critic Neural Network Tank Agent
// Pure zero-dependency browser-compatible ES Module (no Node.js built-ins).
// Architecture: 60 -> 44 -> 32 Residual MLP (Softsign) + 5-Action Policy / 4-Stream Critic
// Training: Decomposed 4-Stream Clipped PPO + GAE + Adam + Self-Play Curriculum

const INPUT_DIM = 60;
const H1_DIM = 44;
const H2_DIM = 32;
const ACT_DIM = 5; // [throttle, turn, turretTurn, shootLogit, tackleLogit]
const VAL_DIM = 4; // [V_move, V_aim, V_shoot, V_tackle]

// Exact parameter offsets inside flat Float32Array
const OFF_W1 = 0;
const LEN_W1 = INPUT_DIM * H1_DIM; // 2640
const OFF_B1 = OFF_W1 + LEN_W1;
const LEN_B1 = H1_DIM; // 44
const OFF_W2 = OFF_B1 + LEN_B1;
const LEN_W2 = H1_DIM * H2_DIM; // 1408
const OFF_B2 = OFF_W2 + LEN_W2;
const LEN_B2 = H2_DIM; // 32
const OFF_WP = OFF_B2 + LEN_B2;
const LEN_WP = H2_DIM * ACT_DIM; // 160
const OFF_BP = OFF_WP + LEN_WP;
const LEN_BP = ACT_DIM; // 5
const OFF_WV = OFF_BP + LEN_BP;
const LEN_WV = H2_DIM * VAL_DIM; // 128
const OFF_BV = OFF_WV + LEN_WV;
const LEN_BV = VAL_DIM; // 4
const OFF_LOGSTD = OFF_BV + LEN_BV;
const LEN_LOGSTD = 3; // continuous log-stds for [throttle, turn, turretTurn]
const PARAM_COUNT = OFF_LOGSTD + LEN_LOGSTD; // 4424

const TWO_PI = Math.PI * 2;
const BULLET_SPEED = 10.8;
const MUZZLE_DIST = 27.0;
const TANK_RADIUS = 20.0;
const TRAIN_FRAME_SKIP = 2; // 2-tick decision stride during trainEpisode (act() runs every tick)
const MAX_TRAJ = 760;
const PPO_MAX_SAMPLES = 96;

// Pre-trained tournament weights (populated after offline pre-training)
const PRETRAINED_EPISODES = 22000;
const PRETRAINED_WEIGHTS_B64 = 'nht8u3ghDz7GgNs9fAEQPigErL4BbGU+VsSXvnUucj2JeQg+A8sYvqXR5jz/Jiq+wJNkvb7Qlz2y9xg9MmtIPmB+Q77Wira+/GEdvyg8E76hGsO+4vOPPScbGT0XnDO9AvtSPvfb976P7ZA95pSwPrknNj4brqq9DavQvpi9iz8laBs+iLvovhHJqz5C1pc9zKP4vO46AD8QoYS+PWaMvoKav74sm6k+BleCPljlhb2qbLS9e8eFvqmpXD53/Ao/G8KyPTViZr6hKby+k6OlvprcgbwnzXS+CB6TPRZFlr6sYZA8mYYPvYupFz3i8gi+eQCRvnovQb5eAOA8lDwIP4x7eD78XvQ6Hr1OveDbPL4nSpU/xTUHvRaSfj8q4Uw/+YNev7Bd077mzI++83ApPUzAt73HLf09HaEGPk9YV74uopc9ZpVTvuNHfDy4X3Y9jbK0vb0UTz6DkdE+7FlNPran4T0v/aU8pLGDPvRwgr6/Uw4+HjiYvW+G9Lwd60m+7S1Hvjt+NL6tfq89cxULPtK6dT5w0kS+HVVGvvpSqDy1Pgu+A/tSvXvfor1UFCq9bnnFvunuk77ZIJG9N3mYPclhiL73x40+UVkYvZrdgLwB84++1DSkvTmmGr5PlUe9BwjhPVZx1L4Z/5c+opksvtFI7b3wvFg78Jx4P52tQb7x5WG+Ew+tPq/Gl76CvgC923QhvozWIz3ylLs8RH1PPkaFjD0Ndzo/7GC2PpPd0z6+dwU+40H4vsHNDb97NKM+ScarvfddJz92V3291LKIPzjv8j7q+j++gBmzvnw70zwvBtG+ZdESvW4MgD05fk++aSolvyh6Jb79SZi9qS3APdd3+bvUIr695rhiPRXnur51FaC+7fxzvtfLBD1aaSw9tHyvvdzRyT3VDRU/e1AMP+uLjT6c9sc+l3EyPv37rb4QkQQ+2pk0vtFdKT6Q7zQ+z1KTPf6bHL2b3J2+KQbRvcdPYb7UCwi8HbzFPtnUDb6pdqa+GI3SPfWmEr9Q/w0/Kd5OvuXooj7l/IG+GIo6vQyeGD3irAM//aCzvY8ymDzIMMM+bZe+Pbe4sr7nlYU9pwL4vsytnT7EljQ+T3oGvunDWDvyiGe+DSgHvvq3nr+J9yC+2/OQPTGCiD0/XOi8WVs5vTEX7b481C687cHqvgp5jz7Aulg+bbbrPIAvcz1bCz0+ePuEPg1QZT1Oo2E+AiyJPU1NfT30DAc+hkMMvezrlL75m5o+VN1CPKG6CD6BbEe+dGnKvXhLuzyM408+jaKavj0mor1zBr89mCTIPitbXz74rne+GPzmPjaamj10iQ+/KThSvBYp+b51RUE+nSTHPjHVvT4X5FO93TncvW3jtLtSFrw+0YeGPiVQyL6lqwY+QManvhjHSr4fX+y9tvCoviqNcL6OYuu9VcrQPSNBh75L86E+jY7JPfmUN767sN892bEKvgsgc708sXM+RiU9vsZtr70UIS0+iKo6P/Hz4z2fH8k9w7BnPiL70r3H0e69sr8FviCOIT7Kfpc9m5xRPs3XQz63GGQ+qCeRPrZKOj7gaqY+lxpSPur7Jz5Ti+u+WQHfvh1pXj6HkhE+KNB8Ph3sSD0NB68+ilIevgpYDz6dkJE+FxbSPqIUzD22PZk/4Y6iPXNiYD9mgKU+gtVDPlKgRz5g0AK+97v4vUi9AD7grII+vZ6hPkgnOD4KuXi8ae2MPRFOcL1v8Hc+GJqFvmzAS77RoII+xlSCPUYczT1lgkQ92IaEvTlXuL4Eq8s9ywg1PkPl1TwRS6s99IDTveTUkrx1DZ89bzYzvv3wAj9uewg++0+NvnPFh77ElsO71OYEPTAcCb/ZfUy7Uja2PS9cwb2u+Js+3ct2PNfNRz7ZvZk+ns5OPivAmbup1ak+3dJEPlt0mT2lAXo+s6SqPJrjn77SIkE/5zbjPgh87b1NT8s9gM2qPu4cEr7+/bY9JMmfvuIGvL02qyw93v5ivtwX/b3cKuu9MX+Jvnfbeb26hzI+Ry9KP6Tt4r3acLO5KA0DPo8arz4LOGU+RJjEvMS96b1n5Ie9qim7PYOrFL3NgMq+wcG0vLGX3b50oR29OehvvuXqyzwZ3Ls9yXGZvQm90b7fFoG+Vtr2Pr8Z0D6FlTC+QeQjvggNsz7+E7Y+Z1TJPnZcnD6VMkO+Cqezvqlgeb85gwi9/SsQvziMqb2GMhQ/FM0uPi4uDj6QDam97rKGvd4jMT+aAxk+JSymvYj3r76HNas+yKXOvmZLBL41I4c8ac20PbSXhj6SfOc+O98/PnY+Tj97VGm9mjiVPcOMmz6b0V+8eENvvsW4az6LW6I+f2ZjvdCPpr7cAEO9nNDcvZxVYLy6Kj++O3MDv5Q0HD6F4KQ+smzqvdu7XL3cL04+Z1rkvXSFIb++JSC+PHKRvcM0Tz5JjSI+9xXzPpgGsL493QE++tGpPzZRCz8mDhM6+rQFvsa9y70WDgW+jkzqvrhEvr2P+sW9o5bKPRtCrT6WObk9HFgUPuMekz7NyAq+jCLPPkDSNT2+/wW+K5OUPvP+RT4Eolg+n6wCP8+xcT4zPJ49+m12vSaqTD4mlWK+iHvBvfCoFj6mh3o+KAKdPuP/Qb7J65G+kE6OPXsu3L0g8nm+s8prvYeft71qRCI/aTS7vxDSHb6r9zS+dWfKviblN72GUmA++VkfPgAt5T1om58+W43jPNDuAj4jg4G81trhPXeNNr8vaiU+dmAvvTlFhT5ogn0+Te6ZPVR4Vj8l7jM+dnvFPacOBT4Ez6y+rMxdPjnvlz4k0w89nTLtvUHPuj1ioLa8aRxyvbt8Cj5DZAM+mRoXP45CdD2mk1O/bWNvPaSj4D308Tw+8K3UPB8NWbyEv5s+4Uotvdi9Eb40V5Y9rD+wPTUlX734kkE9x1YLvllSVL6L9pA/l1sQPl3niz8WI+m9ID6Qvl0g3zxTYeq90FdBPicWBD5NK169Yu3+PeYEcr0zx1c8OOLRveZLJr4jjUM94K2pPu4GZz33IAQ+r7K5vW7kkjvS7Yk+ucOOPq8KCL5RPUC9QcRVPWX0pz3Rl2Q910ohvs5z5bxI9OK9coKhP9aXNb2Fh2O+vQ+JPUIBAL7GSo88eUpIPclgKz43K+G9FiRTPWykCD9RQdA+QehlvZKHij20g+29yCG7uxFawTxZsjC+VrKOvpm/Nb7AFNE87Ivwvhh6Yb1fQqY9iYEFPz2TKT60jDY+xGNKvDjGAj4px6G8LS9hvtfc0D16M84996g8vgNv4D37ULe9PA/zPcAXor4Xvi8/+QiYPpV8xz7bvGi/kP+/vFVwsD7I2e6+teKavt6SqT69P9a9LPQKPxpdDz17x6q8ihHSPhx9R790LSM926gLPkPQED4vUDa+6Z45Pm306b5CWlO+bNAvvkpWLj5G5Uy+UwecvQA3tz5I4S4+RX4GvhsCuD6KfxM+65UePnY6U75zp4u9Xj5WvuedBD6Li3c/uU7bvg/N972PTg6+coHZOzb2T71yL1k9oleuviK75L7rQv09UeAqvr6xE74/3ze9GHsgPkkombo0seU+9szJvva2RT42t5++zvxzPjo/tD5aMkK99OCNvOHNxz0qSAa+rAWePwIeXb5WfcK97VH1vSiSdD4p0Jc87V1tPjBbWb7pISa+6dGZPQDMoz2U9ME+1paEvhjcQT8yvl++aH2Yvp2z2b39gAk+RXhcvQ1yr77bRAK9bdtmP/BT0z3dV0M9D843Pm6WIL4zJqo9wLPfPBRUNz6o3je+gAp/vqU2x72Yqf48hyVevbgaJL3NicA+MNpIPjBWlD6Rkkc+/Q+pvaSBkD4Xobq999YQu5Ijmr5EOZI+SzkDvkyahb5538k9TqHBvmkU772FkU+//uCxPZd/Mb9H1JK+M66nvul3LL8rXry9s8ZFvgathL4ev3u+F6zCvmixE75qSyc9EcDKPZlCgb6EF0u9v3cgviqXFL5IS0y+tlhVPlVjjr32sZW9J++SPRwERLssf4G9xwBwPjLipT2Eipg+WAmTvTZgmD4FP5g82FNjP/raYz2wW34+n12Gvc876D32zb+9wfP5PT2KY7xfuYQ+8r62Pe7WMT5W6js+TqCoPL4WSL1yZYq+fdpZPky+9LraPg0+WHjhvqTlyztbcBO+98y0vv3YiT2RHZe9JCmWvbPixz6Dk5K+97y7PdDOgD7H0Wc9+hK6vP+kxz1a0Ru+kwOxvglHC7+Dx7C+UfD/PXoERT0I7pu+tfivPjCFMb5KyHA+ai9Lvv/iPj4kHtM9tBEPPVz0KL7FOr49ckA1vSvEEj4CA6c+LIRHPi4zir6nqQ++4vG8vWw/KT5tnC4+pOErvYvkDjxkZ829MX5bP7R+1L0tcEI++bXdPTrDFj54xhu+ap7QvkSU0L1lB1m+BPWrPfSxgj4sXpa7QPKOPg8lNb5qrGs/B7KAPqOPoL09axo+YEdfPlrtPT2KssM9QRJAPuuRTb45z8+9Zug5vfKWUr4/T788AnuzPk3DI753GM2/gBSKPiMzq7+0sjI+M+AmPYKYWT6m+LO9BR30vNk1/LuRl9W9KVQdPlbLRb0q+h6+dmlQPaZRAj6DgJs+4hIZvl6WsD7+jic+WjVpPVKPyD2S0W8+64u7PYcC474jvkO8haMNPl/bDD5X5Am+ZzgfPp5khD1bT0q+G10EP286tj5lTKW+eximvSWxBr21dLq+aLWtvj5k9b3A65y8OOZ/vf+Nwb12yQ++BP1tPp4PazyWyP88efRsPcbOKTwX1sa93clivrLR0r1Or/S9+GCUPWq7I7/juuE+c9A4vlbH8L5PpY8+dHTcPsmbKz6U+QO/FNvRvaGHSb43lie+20ACv+MURL/yaiG+KSeLPiDW+TyOlKI/3A8BveJGkL1Ntwa+MwPAPvq+4D3LoTi+fA0JPqXRDboKiFQ+W2QCPc9C7TzWSVk9r8tnPqoM0r53DPs8ZBEiPCp+zr0ktGU+R0/mPeIRE77u1z092d2hvs8oiz75f6K9/B+DPdTagTyDy8Q9UKEOvT6lv71AjDm9ZHScvaZoHD7cGxe+WbQFvqOdRj6hyKY8ZRqaPYs6Vb5Naiy+y/gUvpx2Or5LYaC9UcfIPuIgND86z4M9/OCAve020b20loy+JLhku5rJDDzAzIK+cli2PvuxRr5HS1G8qvnQPKGPgD7wRTg9aIZxPSoDFD6Agpy76tkRvwAaIj7gPCg/vXx/vNj2Zb6Rc6G+uWgEPvU67D2G5fQ8hcckvpSQ+70ZW4y+zzXdPaSc3707IL49ua0WPl0gjr7yd5Y8m6PfvUCxvD43KqO9Qf6evoLrb76o5wO/N9Z2vjfxMD7btrK+6zUOvmCWOD1Xnno+JhNovjfnZb2Dr6W+aOUwvto7UT4jGai/vBdrvvsujTza2MU7EtrsPYR1hr1DrAu+1Cn+PR6cpD69WY8+lsilvAnd1D7KM30+jKUqv9TI2r2TYQA+8ssEPyUDDT8PFju+OyKJvidnl71mstU+puHpPPopor4AtEG+pVlGv6vHFr6lcky+VTLLvrhXIT6whqW71D+4OtS5xL5s2Fk9Hq8CvfN6U74PGuG9opoRvDyVur1jCXe+Awg/vavjcD4PaE49FkoTvl9ovD6rmUm+l50dPx/auD5gsH08BaTaPS1Dnj4MViy+qXuKPoi69755nuG9qTfevQeMCD4FEAg7LaSqviVtlT5dDAa/6WuNPG7lHr4smIm+Jf2pvQ2vID+Zox29x/rlvigXwj4P09M9P2ZKvc9/pjqrmX88k3BnPuZjVL51kHY+oq5FvuJODL/4nB29/9C0PssK+D0kTeE6l+rwPaGUMD3Cmva9RpgFPvY5SL0WV/y9OXx/PunOSL67HzO+wk43PvxHtz3mqsS+a9GrvcdLAz2E2Sa+y2bXvYKwn71T27U+1qFKPjVxRj4c+ts9rv0rPqxXPj3T8G8+/2rOv9pvR724NDI+vIeMvVD1Ab5ixFA9rFDcPnGp0j2BLzo+fTUGvsm6DL+0MJY+B2YYvjSnZ76mw5e9/eGevqyODr1PRRc7LLR8vtY1wL53JQU++nHcvDQUKz4WYYi+b1fzPeTZtT2ihuG9spkePWXD3DxFmkY/+d2KPfu6nz9JZIg+uhe1Pg5hFL4owpe+18bpPZ/obj2daLS+W1osvprZfz4h4PA8NEQoPpSu0L1qTVw+fEu7Piy+dj3Blgo8gTtJPoOZiD3Quxy+JcTUveZPhz7xSw0+7GWnvp02Q75DS5u9pTwcvm2Zez5jyXi+TqcnvwPQML4BPFS+HHL6PUSACD47dw2+jikPvaLfrr3weoW9YbQvPT8nxrwRIYK+/47IPe+iNb7aJ44+criYPftIHz4esYa+soOWPkAXaz70UBU9vOAwvpaqBb+MbdU9eSi8PQyjZ72x0WQ+8sdBPrKwhL54ulg9IFMDPfGGDrx91vK8NhQBvtAMSL6oYMM9gDLcvtF4D7zt3rO+stbePz6JQr68UeY9uBnVPa9Qoj52CUG+5A6hPteWPr1PZZq+D0SiOzjd776zl2S+MqVGPlT6ND8Aies8TKTcvIAXAT7MC4k+Vqi9vlXjKb/cnKW9MTa+veEKV757V4O+aMkSPqaB2b03a4a9G3x8PQDLpL6gK1s8E8KSvULdhj3ifEU9SCUdvucBGT3+i78/hcToPZ0GDr2QDCs+b7atvG/+M76TFc+9iqJQPkRGk765dKa94Ml/PgvADj4hOgi+77uovuNE2r2g9649PDp5vYU4ij5JJl4+83XGvkDFPz5Mx0K+EXnrvvtlyz1/i4A+3+AnPvWCGD4x7N8963c8vpbBlbzG/e29CKJ4Pc/0cj6q1lg+t97ZveNxZr6ZIc49UDoJPQgJB783kYs+ZixqOzRNTDwnNXK+hObbPkXL5r44Ws28jPC/vx/OAj8qZL48VEqWvrvlijy/fcq+8cILviiW1b1p20M+60CgvQ0mpr0wYY++mxWHvhnXpr0G65o8EHQhvkRUQT7oNtQ90DTZvZwz/T04j9S9I8UsvgTfnj70CUa+TRQHPgcQtr3afZY8yYjcvrzwLry2C2u/lgaVPvALZb8Earm9G16APlO4fb1Offq92ZDxPekWCT3dCxO/TCOWvl88Jb6QyzO+sqrAOmqPRLpS1o89psKdPVrm3ryNBKK94g1qPldNJ70aig8+dCyAuPoBXz9auIE9h75ivKU5l7wTix0+T875PUFHPz5Gib490R4/vlzLrr7I6k89s0QZvTlb1bw86JU9Ksa5PSLCWL0y1c89G/3+PCCqhL2mSdo9rkR4PWH/wT0vXVq+0oAavUP1Ez4Qn7q+E9xOv5V+rb2/whk8J549vpEba76Ufoo+MuYMPiUyHj4mk9a9SUrjvEqzrzo4W7y/Qz22vqsvrr9rZXk+cy8RvpCkq72kOiu+Xel1vaLSFr1ht189og1BPuibU76mbaY8lOdLvW1LtDy+mTe9J2uYPgCXfL4KB5k+ncosPld83D0eTIE+4rSyvvrNqj6DeJk+cdaivboFMzyLxJG+nxqfvnbu/j3ViQ6+KX5+PmcdU71KisQ97Lk1vl0VIj5ZhwK+Q1qMvifSSL7fUoG+NlydPXyuWT3H+Wo668hSPumP0DuCw609GLRZPo1KFD3I86Q9n1gvPpqh7TyeG+09sarIvR382T7jjmG+T8jgvviwo76+o7y8ylCjvUZQAb7qMCM/9cQ8PiXhRT8ZyZO+RKloPsLdRL6Prhs9/ewPvd1ZYz7BjUi+vVbuvkOcmL6Vaxq+v6QrPVVk1b1UL5C8rRWVvhFvwDsNuxY+KiSOPdo0xLt/uYA+7lU3vSj7yT4cKVA96bEFviznQj0EqsO+wxH5vTIUkb34v7c9ZAMnOV5RuL7i1Io+eYuTvrWlw73SvMs91QCgvgHUOL24NVW+NnacvXK7b77MuiO+SNuqPYmd8L3Aimi/tMwsPUAk6by4SpS8EnK+vThV0L0nfTs9fws4P/xAKz+jOli+mkArvDdOVj4FKJU+bF9uvvhPtb0C7ja+2O+QPhesgz0rppg9q/OVvIHp0zywCsC9bfvFvOOpST4kHek+AlkGvwsjjzwmWro+Exa3PalfDj5D6JW9z78LPrzdgj2FoOe+SBGSPF/ti74hPOC9W5uDPX2/3b47p4Q+EJ2VvTx+yT6rUwQ+mD3IOfmdAz/hCo0+F1KWPY+aaT1YGIo+7V8FvZXlob0FPzc+h9+rviDghj5S4oI9tvYsPQDjfj64+r2+/OsGvi3XjT5Mzqe/6S2TPkviD7yeF2E9ODdnvobuoT7FxSc+Upb3PW1D2D6eJnA+6SkSPzhQnb71ZGa9/NktPXfjDz52FsI+ndBcPtadCj5s0l69X4gAP+QEGj7mB6O+ky5SPvbo/T4shvW+bbdKvhO7VL2sXOM+30UePrhLWD2NTqK+qFNNPK7cAD2XZay+lm42vnKCqT3RQni+9L0SvZCTfD9FtmA8rXvnPuXQgb5zpsc+HIgCPpDDlz7E58m91OJPP+DvVTznwx4+TIXwPY8Duz4R0US9rkZYPTo39b2ho3++TUKCvf/k7b1+2j4+zWyUPe1yvz5WcVq/5AzXPR4muT33T5Y+nFhGvmm9jj7WBpc+CI7mvv1QC7/hoZq+q6voPfyphD6xsJS+08jJPn+ho74Gj7Y+BsLKvHzuyT3Fhuc9DkmLPsnMqj5HMee9oqp7vQyxkD659KM+35d/PyadVL6z/6W+cM2MPAwFNL7AKXm++wjhPkRiNz2/aZq+vQSgPAUuNT73GKY+iJfPvPR11D3M2F+9A+HSPoILl75z+xK+VURJPq72yb4DnQQ+NSeyvtki3DzTKwk/rFSzvQx3GT5qLf69VLmkPcBupr1kouC9gDm8PVj6qz5EPgw+pge5PlUQZz6EXi0/Q9B3PMFnhr20crI+pd7yvav5nL6CdOi9jaQNv1tpJr8HwyA+i+uMPvJQmL4PU08+hES4PTT+Sb0Mlrm+sZxtvkTdBz63hG474fmZPTtgZ74kOf298JzvvctOPD/LeQW+ubl7P0lg+738xbw+naxFPIK4yT5xI8S9enIbvqMm977gdOM8Ojhpvl/FxL5Wzim/Zo2UPRtMCz9Z19G9bOEEO8aLRb1ODIw8i8A1vjgVML65zoo9ou9ePhpWd76jovC9DJMMvUhsMD5Oo58+z70kPLPtIb5ATz69XGzeviPMob36HKY+W2mAvi273L1RrJE/FwdWPlZNFzy0AQe+ivVdvrgJjD67T8u9fPWSPm54pL3SKYE+0WuAPsWbjD0Y9Yg+7WIXPjPTqjzT98a++3bZPoFIDr8iMCk+q7bhvVpVnb4K1h8+4JU1vtl1Yb5B9Go+NcGev0KHqr2+ol0+hKzuPXhlo7sIJvE9YUu1vo4Nrj7ARTQ+Ry4COsqbBr2JS6O9+G85vaCCwL5jWLo8B7mgPf7tvD7m9im+EsA7PRmWGT16q+Q8yg1tPQRl4D4tOT2+gyurPhAZAT4vOU29R3+ovPmu/76bYi69m1Y7PaK1sT0oTTA9LmsJPd9zHT5fFz2/wKpAPnOkNL128XM+lNlkvtvEs71aZ7++pYJoPoqriL6eIgM+Kk8Evs6udr7MxjY+8VxpPZn1Tb5gMEE//2MGPoc+XT9scCG/0MiWPjJPx73vlh++bS77vP6MCr5z5sk8omiwPSxSir75sKw9j8Acvda3/T3P+Kk9/8CVvc2YMz55nzA+bcAFvcXNzT0dYBE+oZiXPqcAdj6An8M99a4ZPnREZb0Ymes8e3m0vaU+EL8Kc8c8mIpwPq5IlL2oHEQ9gUOWPGYRDr1sEgW+5nK6vf/VG71uu+y9ayhKPlgjTD4yIpY9ydhpvBPY9T1D85G+ZYVyPsNBpT5JySs9sze8vqqYT7zWwkw+5RuNvro8lj6SUCY+WxElPnyhET+LrRw9PNGePvzsD76EhkO/3cQXviBmNb9/4cA+IZYBP2NuAz9d5oG+iIPFPFCooL0DuZC9AvkRP7hgDT0F4o89kbi/PbQIID2161S+3wC1PdFEEb2g9927eKfJPbDQSz5uHz67L3WNvaljd734ZuG8ZQkJvazsEL5h5/w9PhrouzOB9b14GLO8GFMTPlTksD44xW2+Hf8avmn27r2hO5W7xriZvbOWeb2mLuk8zZVPvnZuNz30IA++H+mQvj30vz3iwgo+SdphvUSQoj3PxVM+gGakPY6vvz2arCs+OqS3Ped0FT4neA8+0umvPkYi9r56NWm+f6Nzvk7qIr4m9v88CotIPXqZVL5vJOY+Te+jPgKih76VEhE+6I+FPZdpbL0goD29wV6avsbdaz5Vp5G9JR9kPTwdO70/XPW9Kl11vOZuKr4oaWe8hBxJvjJ+rb6c0pa9ERZZPr9YuTzmen6+Uz2rvt0D6L5ARpQ+Y0jkPgJl0D7fcmo+1IZjvxymfr/aJ8U8qlZiPmq97L1OYrs+udFIvmDd3b3lJB69eW2SPX+jOr4NEO47CbWUPcdVwr2QQ4++ySNIvqj9Lr3L7Bm+i9iDvnPW0b5IIYi+HBWzvb0k270tN5G8S4QpPuIvpD4iXbY8emEMPhFwjr77ZUg+rxQmus67ZL4avIm9oycqvg7XCb6AypY9TPRFviRrnD3GfRY+lKLYvnGzBr/PTiy+qMAdPcHPEz91Zrw+I8Y+vvr5TT69/Y49oY6uPmQ1JT4aoL8+TK7tPJ7tE79vPOM+8NIzvvTRCz5ULBc8M+jrvoqtLj6JejO+6DytP94HoL0oHwk+HLodPUOL6bsjjxc+MMhCvu0qK75Ty9g7LN2IPnLaET+mpjW+ce+kPuwFUL3kx8S+RPMKP5onUz27mwU+ZrNePdgVvT5bapk+3/a8vgpqmz7cOgc/bUSoPBsJND7APgW+rLQqvy8gZb0a9Zu9b6RnvkN1tL26yAS+68CiPsR9UD5KWTQ+ZK2cvuk/Dryyq5o+NXmVv+7woD1sqZO+NaqwPlmckT5Mxsu+oBgBvtal/718unq+VAhnPVOvKL4rOa2+5SGnPM2nA7/l9zY+Yz04P2jjDL6a2Gi9wYYMvpGZnz6K2Ls98wkcPiVzZj1Fwz4+87oMPNLscD5YetY+WgrxvNsc4z10/SY9ulEjPe58Wr5SSw0/IXKKPRrboz6Mapu/cPo0PpKzqz59DCQ+Nw/tvADKND6WkfO9X1LHPRZZI75Nmsm6wrm+Pifie755gFc+2J6xPSF8Wb7Et1e/9ZRAPm/bYr9iEYs+7q0ZPmO34b3UqGI+NruVvffDtr3VsPy9HbZNvojuizx+h2a9xj+BvXWXgD1MFaU8dsGPvklOBj7xVjI+MSuTPaMaQz73908+YvcoPVXrdj4/faK65MnBvQC13z6orLg+CapsPRUxuj60Jjm9FmIDvJI0rb5ncGa9VeT9vZXIQL5KnA0+ka8hPqRo47wVyI49IdpMvdtuZD6zGD89DnrkvI4ZDT4iHkq+EfksPtbmgr721r48SWhNPrJDnD2LGry9yXUQvguBdT7ZWCW+PXpnPvk4HjynGxW78HeLvkIcSr3D754/LLnPPuILuj9V9oW+BQxoPdnRLj5Ew5Q+ItzkPafKWr7rcRw+ZRpeviECKz4bzJS9L9VDvuyODb55VFI+UT8cvg+cdz4TQpM+vfp/PhpvBr6fZE69vw6oPPX8Lr6iNSI+ylX2PFtPCz3FzZi+sLBCvgEwDj6g3y293TPbvo7K7D0YIU09DrdYvldkeL12Zzi9KHt0Ped4i72W3Ws+1VRrPPklxj07bdq9ixC+Ps6wMr6rmbG8f1OUPUl60L7Xops+GVM5vlEBo71ZCdk8W2cPPmCV870P8MU+OyZvPpizhL2jQp8+JPHjPjHP471nZ2u+kQXhPUqNyb6MYvE++Bo2vyEJkb4UptG+J+y2PafuUb05sHI+rufJPiR+Nj5XtAu9awQjOjyAyL6Ieh8+Ak0pvn29fL0LaQg+/UgnvqeIjj5ooQg+dePLvTegx76QQEg8Kh93PdIvO76mvZG+LZ3ZPVq6ZL97rSS+knfvPn75qz4r4Aa+CLPXOy8M+L21WbC+uSwcO/WDpT1clvu9pLdPPnsCV71Flp++Ev3oPuAUAb0SohE//Da/PCBxMz6uI1s+IS0ivkoMED5Uzy295pZAvkB2ub1InHE8kGe7PWoCnj4ynYA+gXnqPuLKmT6xTCO+H1udPT9yjr3j0wO+UPoXP2bLvz7x+mk8krLxvRgSVD3XE4C+gCu7P3K2H75+3RQ9xcvqvXGJi70JFeI9zAJHvsCgH75EQhG9TCCbvUy7ub0dOwk/whg7vqXPCz801EG9n2e+vs1KjD4Xicm9YUSivYiUVr4d4Wc74HxgP9MiOb7HNd694iy6vVZPbr4e2M+9z9ObvphSiL4k32O92jPrPetSLj4KOya9m6bjvUO2XD4wJ/I+RSyNPgth/70pQfO9/OiMPrKidD4l4js9GcSbvmHvDr/g+HW8enDVPkCsjr4jlTI+wA2Mvc4SAz26rmi+5ukkvupLNr68uIG9lCLhPtQPgT0VR++97WOKPsbwgD1hKQC/DauTPmIMs73lgYk+wSKEPfQA8D0XT+u94Zc7PIq9u73kBoe+8nqoPhk1Bz4ICIg9+2KUviM0kz+Cope9+PphPt7/qD5iNam+z/4AvyCZMj7AnPq9ypOHP/BpOz62hnW+1NbqPM3CDD7csUA+TydRPsbtKD5j6Ri+DVbAPpt8gT6nHCK8INuDPhm12DoQNFo+h4B5Pn4/2r38LzC9B5sWPfNbST6ksia+uVVNPbpCdL7YgNI+KWrfPXuNrj2DN/49B34hvkvfKb4tNM+8lCL9vZFn9b7Yw8i9+0k0vQor/75wGCu+/o0evvRfgD7SFdq+Z+BlP/8sFD7QLc4+0huFPpWJmb0UONg8MsXBvbU58b3XSww+4Kj1vetmrz7EMFG+tBXfPoA6CT6MNy09ljsqPuwlkr33/T8+3xQPPj/jWD01VLM7r3UJP89eOb7fYBQ+7W6lvTgAjD3gZpg+gvsuvkMfgr46Y1C+93htvue4BTtfMzk+tbz0u2EelL2BAhc/ULiWPX0heLuR22s+coXEPgVHOz4wAge+5hvVvew0+D1NPzm+HL3ePckN2z2mOPc9CUnvvXshxD0MSP6+tY7zvQYdWr8dNXa+5R9GvJYkNT6qCBQ+NH12PkKXrT5tocA+4xcLPgRF073qoW69o2U/vpzl1b3+T7G9hiYzvsYzAjz+BTa8pjG3u3P46j0Q/Xk+ClY4PkGlfD0iD6s9LhKWvFMlI772JSM+Ecc0vtxTLr4qOim+UJ6FP+6zYj7stmm9p3uEPj7PVL5tcee+SaLJvsQHZL6WULC+598jvmKFhj6tnR+8/BuSPtiDnb2sScQ9j53vPU2qED4JFMY8GlWIPJ65AD52fus8YQc6vX6hzT0UMVo6cWVPvlWXsL2H2Bo9T3YOvtgCOz7Q7n2/pTpePWPOkL/2AmE9t7OCPkxHiL3H8Aw+OsT0vVfjtjvMMao86WGvvinPiL7KVdA9P/PQPaiM8j2ZoBK9xt7xPUr8I77R8a0+MzfKva1FgD7G1Dk+5WdJvRbYg76DzxC+I7vJPM6e7LyLqoC9hlipvsRFcD29SU89r8oFPn3Hhj4CfmY8s1+2PgXorbvfbL+9PdlVuxyA2T0U5pu+QDtUPSdIzT37u0c9t59evAUPcj59o1e+W8ZJPo7WLj5y0re+EQLwvsG/XrstT34+45OdPWZtHz1IqPc8em6uvPuoPL4oS9o8A40xPhBv4L0XVBk//29NPvEpFT9Qq+a+Bt+IvbBCvL6vea89JK8nvgYUZL7z2V++k8j1vHP5Eb6aLq49rkwMvl8fkT6I82e++raHvtcEED2i7So+VouTvQdfXb7sj4G9hFcYPq2HHT/GCpA9WudpPrBJzLxGzAY+sl6uvivkJj+ncXi87Q+aP5pp9DsyGRk9T+jtPoOmJL2eW/m90hX3PHOwnT4WOia6XZzKPrzyWT7Wsoc+qTTOPeix4T2PNbS+jP2KPVxDQT6Gq/+9rxq9Pt7R2T4UUAC+oF0fPU5Pgj533HA+9qR6vezbTr0D3h8+lnIPPq4Q5z2XTw4+E268PeRrOr4dSxM+3x6kPW+Q4z212Ug9/1OGPv6ARD7kAAo+EnxvvmvYF70xTHC9K5zLPD3C/rtsOzY9iO/qvT4IeT5Xco69TlhTvn94jr44wqc++YiTPQe9WL7wArw8OztEPX6BJL5Yd7Q9TDJGPjTZ6DzvBRy+tHuXvRjQlD2F/Gc+UvYTPu7D0j1FynM+3+Amv4np5b5V1Mu+M5c9vstPr72/uru7l2q5vrmAfT62iUQ+v1Xzvn9gyT1K+pc+9zazvvxP/b0zvHe/9ThmPqE55D5LTZq+tuzIPklmI74qByS/DexkP8rMAT6jPxk/2oeKPXBN3j4cIBy+avqSPuLz7r3uo7U+MGcPPu1OqD4C5iM8kLPzPUNLhT6E8aO+AoqOO1WBNz4LZYI/wzgxvhPmRb79GDe+nrM6P5Setr4v1Dc/e8ehPoav5L1gwqK9Los6vVN1uT4Vtp2+5ZT6Pjnk9b3JdMM8UgwlvpJ8OT/oeCc9LxnKvh/2lz/Fw+o9GymcvSTdjbxRG9S88VZhPeTs0j3olka+0YIYPquqYL1wKH4+OvbOvttDIrz2/uQ9acpKPVUhNT5iX1S/DLKNPTvWpr2obae9fGzavjk9lr5YfvY+AdLdvRHGUr0gbKK+HtEJvWfXKL7aU3k+NTCkvt6zoj6INVs+cvmaPT7QrL7T5q+9IjukPrZZpz2tJNE+LKG6PF9i4D6Bo4y+IqVCPssqCz8nOeW+rJ+RP8Pznb7Jq/g+8x0GPoNOUj4B6QU6D4s/P1CPqb7Xdp88xKxfvoP7zT5JBCC/zxQ5vYIMj70SIX4+0cT4vV7Bv775daA+BJ3/PPzWgL6TCk6+hUGWvUuzEj8MWA2/doKRvuB06by5dtS+qG11Ps7WWD5OYCK9xBpmvhJ9a781xdE+yTLavSv9/DxNGGw+aJzhvbVxmD7ax8a+9QWvPmRtI7wnrU2+HVYnvO3WXD0BFwa+SNycvZXGq76Vm2w/hwmOve0W/D6EEhk+82RlvsFoI7/3Yvg8k5nUvXUsGb34Mac+fjSZvXwr4L5eowu+OebZvA9eLj7aM4C+tsiZPk8d0T0vPAU/TsiUvY+FLb6T906+xYQEvuwwo74ycF+9u5avvovtjr4cQjS/NN6GPeT7oj03MGK9f0h0PN3C9L3NRGy+U/IiPtTrBL9onoE9/DaPvOxolD6M/4M+n3RBPvw/xr2Ovg++nPKMvjc5ED4IYvi+aVgevj91bL2DQbE+xceuPhIP0L6DKZK+NUIIvrN4XD0LvCS+D7JVPdRzIj4bsSY+KfYNPVnj4z4r9tW93BDSu8Gmvb2LhY29yAiYPMqFjz6wL1690YG8Pj6GZT7a0/y+8+rOPkcHxD3a9ow++aOcvTlYarxXdsm+Ae7tPkL52b5NmSu/nftNviOQAz/Ddhk/4lKpvcNXljzAQ9S+s4iNPsv5rj2wktC+bS+WPvbHFj6xlrM+9cbFvj8Gnz4qkS2+xyhKPnnhkTxxVKK+liUKPs7dJD9NBF++B209Ps0P5b7nXq8+TX0Hv38Yhb7SHgO+YGLRvsCy/zrgE44+GnHQPLTVMj7pzsY+/LxdvtHDpD3s1yU92LzFvuY1IL0kRrg9RaThPhKl1DtaH0E+uZk9Pm4e475z17y+G5PLPNfcCz4EkeC+UFmXPgLCn77sgDq9CmfkvlYUvb4FY1w9EUSPvn9GXz9EB/Y+NObnPTSLvD5Rrk++6Vj3vqbdu74d6Bw+FeMAP7yXkr4XMvW9AI8fPqw4Xb55uyK8Pxbdvn1zwj4XyRO+K4nlPd+FRT/YaBo/IsmGPkMdM76GVb2+7gemvdx/F74EoxO+2n/KPpwajD4EXRs/Inz6PGIdLj5KEQw/a4qRPPErFr5zuQI/ZExbPgvyWL2UKd49TFA0P64NBr6Vba49E8GWPSGwXj4Muo++mc+LPqWPR763uym+KrUfv56HoD1tDOq9b90lPmPUcj7fj58+VgLDvohvEL7ETbY+F3PbvhUffz7Zkz4+f+9lvkDelT6Jss+9AGWqPhsMgT5PqzI9udPIPn5aHL7ZJSA+ULEMP8AWNTxIbce+pEZ9PpUKeD6FdO29bwxMPkEVLT/M3h4/wBMjPsAz8zs4BF26k2qPPiofUz6hZ7m+dC5fviKgfz6spyE/Lew6vyHwwr4sR2y/MDCVviTOc75HVNY9X70xvoP0B71x7TK9UcCuvo4zYL5qjuA9BWvlvbhY5zwsUPi+QzKqP+O2ID8Hhki+sBXnvYmgtL7p7q++tkByPVvLpL6j0QW+dOaXPlzM9z6FPp++6vPgPGCHgz5ciiQ+WrYDPSMxKb3rJq++JeMPP3JnID6axfk+QFkNvSX2GD4WLfc+EN6cPs4Ddb2vP6Q8DLu1vh2RzL2mOW6/UrwEv2wbBj6ioTO/20lbvrFnXD3IKFg+dci5vVUxPD7WVRC9aYaivvVBuL6yiZW8vieluzuWE71H6oE/ylKWPZWWZLwm4bW94mEiPkP3Gj7RbNo+mQbYPf4Mwj4NFFQ+9FLAPvqfHj7x1Fu+paDyvVO3gb/hspE9FoZTvVE7vz6JbZm+LgEzv5SUp7084oU+y4YOPmiRhb1Y0I49SziCPr8rGr6bfhG8aZg2vfk+vr6lIpC91AkIPz/Sxr47ue4+azofPtzYnL47pKi+jwnSOm1rnTzFwIQ+up8ivj/Z5T59R0Y+UOCNvnOmRb/eU+++7cbEPvz8pb6H3gu+VaivPme6gT8uUs4+p1o8vmjIU76MSR4/TUcuvakXUj6urV6+OT4LvuiSWT7aMkK+TBILvk5D7L5FMBm/P+F1viwfrz7e+ug+kho6PUAJlj4n73S8T+/nPQPDjr6uiKe+VlU2PjIe3D2m4KI+doGWvSa8OT66zeq9PRVhvrJs5L4F0aW+1i6zPsP2CD/6AN29+aRgPt3URryRF4G9YkENvy26Ub4gFoi8TSqBvsAQK73yJgc/WHsaPzFNsz46NPC+Q38LvssY8j6qU5y8Lf5OPl+4k71vSuw9+7KTvYQ0cL6c7a49an7Qvl99Vz4zicC+g/Qyv2Xsm74dK1g+3ITlPoW0iT4THiA+ZwD4ui48sT71tpK+28a+vRz1gby9rDi+vz/SPnpl/z5AB8W9nbGxPqM4sTwbMMW969U9Phxodj4LP9++cw4nvyfk9z1LNOC99+arvelRgz6aTBG/ZEOpPqB9Xb6MPVY8RD3MPk7oAr6Mewo+rJvIPtxUKr+xfnE+RrS+Pl5wuT2cNOo+FW6jPq34aj5/Igw+B9SXvm4BZT7iVwm9xc6GvDZsCT/Gm2k+0VH0PW8gYz6qO0q+JgaDO2Mm5b7xk6890ZIcPsXfbr6T02u+Eh/Fvfz42L3Aggc+PF+6vZfZEj5I30e+NwPTPQ1oPz5TRlu+NVaevqLmXD6sSyM9zmwIvsgxyb2uoIo+S0UAPy04Az5w77w+k+EJPvT/3D3ghRy7SrUCPk8Uab07bXs8xqCDPqhfrb4xTCq+t+T/uj5WLDvs+Ha+TPoUv4LpZr5nTQy/HOk5vRd0Gz7WKbU+12bwPVUVnT5wrdA+tnLevA3+vb7Xuq2+G2CDvnHcwj6O8Fo+82r1PYSxtrw9/Cw+DzO7vjQnmL1dTKM+2wnBve6YeT68yVQ9OlMRPuDSNz776DI/pgAHvlwh5L0qbQo+BGW6vkVimD2R2Yg+lHCSPog8aj61FEA+Hz8+P11Qhjz9w0M/ZTf8vary4j0UV5y+QKehPoIpbz9FOw0+w3dFvmk0H78ZHxM/0KSoPRHK2b5magM/+JBoPUXFwL088GQ9FumDPjnka7/CTS0+oXkAv7LhFz55Zyw+4te0PlJqQr1x2Wm+2sXHvXfxlz6eTZW+e60Zv3vWrD5KhTw+4I0BPj74+70Atdk98N10vj8xQr8RkhG/zvX5vuD6kL3Um9c+1ixnPf2LGb6wmN++V8AevstDrb7Sxxu+e1JsPa5hz76IfSe+fqYDvhMhDr+Vyza+46KTvLhv972OcQu/alZyPMUEPzwuYVc+cWB+Ppi74j6jx1g++DfpvVoWvb79VXI9fTmDPgPI4z6btpE+l8SEPuISYr0rlY6+e1PLPQaHWTtwyIU+mf7IPgZyFb0CjjA/aR4TPsGG0D3vjTC/xaRjPSj8Tb5timm+kJ8UPvjaHj9tIpq+YmC/vpZd+jzumZW+JDLRvtQRLb5hBz8/FPRMvssAbj4vJ+s9lVfEPrV+nL4sUIy+0eGGPpRAO77QHea9V9UNvsZmBj8iaIc+ZFqxPT+ZbT5PxN2+QoWCvsrmYD3KYvW+94i2Pq+r1D4Q0jM+X6aNvcS5xr4F77A+bqJgPrQ36L4U2tq9SoE4vgfpVz7f1MK9nUjCPmNUsL58dgK9dqKBvRQpK74Gnfe99crXvcBLhT6TaJs+eZ5pvgamgb9AoRC//thcvszOjDx/rbi+u21nvkHAjj3D+Ms8qevMvaCY072Ywus+IXyOPYlSHb8tige/AInXvdh7ZL7xCA2+PEmGPluxOj3y6as9NvoKP6UD8z7Llgm+8ARmPSBr4j5Uhau9+2JaPnKxJD6407+9zU5Ivu7FYjtBDJi9Ia0CP3pANT5q4D6+vmOsvukwxL5c+XE/V1ivPp8wDj7TX+Y8VInaPnzUVD5qDdO+3/R9PlkPFr/koze+Zi9aPgmb5j3YYoa+hn/WvfLwT746WaC9PLmvuofw3DzcVYS+UaoNvkES2r5Zzy4+ELOXPR9PST608zu9cmKqPWJhQb1Jegi+UvcPv2p2LD9btSK+AbdRPnAInjy4faK9B59CPQFhxT7Q5B0+fD+cPnpEZ74fpTQ7CPdmPW4cDj8iDhy/HtlDvg+ggj7fMdG+UMe4vN+Ho72K+Yg+etqEvp/cUz4kMsQ+iXGDPuY45rvvW0w+nhgOPXXoeT/TTE2++JgVPmxjgT3X9Tu9E6p8vrlYwT1+D0Y/3mwMPy9hrL7vJz26+lObvqjyvb7Zj2G+JAjrPvsY4b3vBHg9tBVjvQtn9b0OcjS+XvuwPqbmqT6SqoQ+9+Jxvlh5Qb4Uc7C9SZ40PocqoL5lXs09TPKxvMf6ST654Yc9I/9kPj164z1cgvg+ICKkPq8Hcz6QNia+keJEvqdLBj+tAvw+Xq/XPU6LFT79aBU/2pGSvmNFSr5X9T8++qcNPwcwej3cQjK+LPQ+Pgp4hz4UCRY/taQevjlreT2Ki2c9Pfpuvqg4TD1SSPU9tvnhvoEbhr9N+6i+FE1+Pf3CDj1ORto+XeMFPl2HFb5/uJ8+r5euvJ/xnrwrwMY9gMitvguzIT5kQe4+S2GyPQZS4T0o2+C+NQZQvlishz0OExU+LbCDvh7i4r1XABO+q2Mkvm0xwr4gWaG9zPNxvC+TZr4aAo4+wc8IPxO9KzwxjGm/1gb7vTvLQ77A1Ci+qyP7PRWrA79UGhg/FvI/vs7jkz6dn8m+FSglvssZdD757Py8yt/RPPOoFT/TQzY9hP6VPsH5jb5frWi9zGFvPqz2Dz/heZI+ZEPGvmoGUTzxgAQ/3hP5PqqXZD5N/ZK+f6xsvZ/2rjyM/Mm9U9SzvLDpeD4I+Ry+6/ZZvRzhtT4W+cA+pnPGPleCUr4ZDu++1G18P0GcrL7LVce+jc9TPreLtj69E7s9Fq8cPqzaxT6quV29Sq8oP2HAOb4YrmK+iabqvczQvT6rm1o+aSdZvoPWD75r5xa+USvpPP+UrD55iMO+ZeC8vcoqlz52DrS9Tsq5vfFThD1EBrm+/tOJvr4R0L4/N7U9q/rrvAv4Sz0t8sG8b0ohPjTIIj+jHeS9Rqd2vt+K0j6eW+K9Y3BePlkFzb6tY4m+hoMIvrh6vz4IW4w9SgMwvi1vRj76eJs+xVrZPW38tr3W/789at5nPq4vC77CmPa+NjO9u8PzRD6QPqO+le9VPcwlSL68lxS+YKIpvrNq3L41iDQ+FwdPPrteyz3ZaFK+RFGtvmvUiD7pTo4+ZJajvkpQ873qouM+Wfzau+pzyjvU5dw+wTabvqyh4b78AXw837Ffvg3nH74/oea9uIgPP2uXzL4Cbhm/BR09PbJGrDt34g++ZcaKPkLlQL1FSxE/8/QfP52psj0Bzry+l+vXvrW0ULuenJa8ocXYPLlbRL5Mxa4+UiyMPiuZy71yQ0C94DgMv8VTIz7c8ve+hDDJPToZEL5Y2F8/ET+QPXZLQr5HCTC/7vOnPrz7U74D7Ko+CiN+vnNwQT/j5+89baCVvS78GT3R2na+NoTCvlCgpr0cOOm+tz5zPk3d1z5hUtg+GEvPvV2TB74KDxO/2f3ZPpnhLD3LoiE+qWBFviYRJz9i6yg/7bM+Pr7gwb4HEzA90J8mPjN9Iz94che+Sm+GvsNy2jzXzQ0/reEOv85lPb2dhom/6/j3vkuQmL71yd4+2AqBPPW6ED63Iuw+nh6wvrALDL+9noK9NuZgviqdNz66mha/t16NPjvUDj8h5De9T1AtvqNTbb4OHSi+ppGCvukooL4lxh0+igHtPqJ1qj6IhoM9SgKuvHMkK75IeIi+7aFVvtbUHT4bxIc+KbgJvcz3kb8ZUI8+5TvePXwXjT5mrj++ilSxvmxDYL2oPU69hsHQvqyc9r5VTbm74YC5PSRN3T6YLwo/bKPXPgcjg7wuxOC+taMmvz6QQrk7JSM/KP6lPryzBL+sXRM+Nh0JPyDBTjxs+Re/knAZv2qI074p5wA9y91zvj9IRT+5uYc+Yf2/PlR4mj0sB/q+49DuvSfTnz5FDjg+GuSKveLQfb5aMim9egZcvoF1+T6zHZe+ULEFv0QzZjzL2ww/tfQHP62yGr6MbGU+uZq4vVOowD6vcr48qtiMPH95iT2DcSI+2aMIP0GWYTwHdAg+ebK0ve5Rzj1csaS+EOyLvrrR/D5ZddY+GClfvUnTxT2aPwS/Q7oCvnVW7TvmmOO+oDe3PeCx4D3AL2I925YeP7uyjj6N2c496nolvbk0AL8Phms9h2PFPnQXtT7bVjc+ihE1P0zAG76r3jk9NGYLvii4fj4UMnk/YCOVPX5ei77doDu+xqQTP+U1OL3877e+yYW9PvJEpT0yFmM+AYcgv2lwhT14Iqi/byWcvV4lojxHlN89Q2f9PRMpG75MJq28nV9OvV1lvr7SWXs+xDqovt3dQr+u9Fw+wF9VPzJXMz/ZNGo+2iM5Pmtb8b3l6KK/SRNYPfc+Cb+P6848iTcfPjpFfr4VEx8+emgMvipUWz7rEyE+6rkBPxzDDb6Z7OE+GnO8PTrzaj0OqkQ+foKzPuscCj/1OFI9RhmivI5kcD5OLYY+8Hi2vrdTxLvqGhW9jCyAPr4rRD71Ub2+3in5vCAGl77itpi+iYLnvny1CD07B0S7F+RAPqlVm76bK4S+cgpXPus/Vb0mCsk+lBlMPv04ab5m0ag+dno/PpNC4TyPes0+Sc6/vdBzlb3WLzq+KXLkPitjqTvaMJ07Nn3rPiwDEj6g982+u28Kv6QNzz4phgW/7l6avrnGEb7OsbA+rpUJPe29Jzz6TZ4+UpeWPhlvTD8s8K++wpqJvjC8WTy2W1M8jJVGPrmMBb6Gxo8+09odvSjHP77QcZi9V+IXv9Ws7D4LkZM+42rOPgtq077vgjK+HESfvn/lT758QNO+DDRLPtGuwr4eUB0/pnuDPSvey76L6KE+i6efvgx7Ub4NqqC+vlr5vfV8QT74J3u9MxaSvLZB0r1le4K+xqqkvlaszL3YtEo9JEoyPhpqvL7I2oa+Og5GPavXrz32ZcA9YyWaPuk87D7XmiQ+DiP5vBEOzz1w2iu8dIoWvjs7oz4ZzPU9zKz6Pms6uD6M+Ao+Uvoqvqnzmr1HKyE+kkcVPQS+nr3KKy8+/vCSvqgW+r4B9h+/A8tJPr8aFL6eWwk+H10XP/octj54nJU/IVaCPinI4T14iMA+9noQP8L2KTy8W2S9BBU3vlxlYT6lQAk9ca+SPP+oED8TgmC95IhLvdGT373jAP89S7UIPjd73D4u+109ciWwvUyJ2bzX4Pw+r2a0vh6drr6VV2s9syG7PIDyOD7q2eC9brFqvQsKST7dfZe8iIWlvbkBhz4Twry9OXdfPNkXJz2yEYQ+bXsXvOodOD2t/Zi8XZrHvVVITb4kQ2g97YKEvb7nkj720Ii9b6Q9vhvAvr1qvFe+drowvuYKrT5Kzcu6vriGPTd5VL7/twA+dbbEvMhjmT0DGMa9QWGyPCT/nb7Nx469lbE1vgb8WT0ZMhg97ifAPApGm70Dq369gyXxvYb0qz1C6aW+49gJPsDVPb7tPWw+0NqzvOQYSD6D1aG9HTa9PQLemD0cUcY8RC9nPqN5kTyDyd67FudxPmA+Cj6YgV+9bjwKPjiiHL5SLTE+3yJKwOqSDsDlaaY/s4bgP0YMQD/tF0s+OZsCQAAMQr5u+nC/NpGwvNzcQz7OiCvAsF87vw14bj+KLqu/QPBVP0l+jr5j65u9G0yQPxkqoT6bnDM/Q7SXPrGs6TmCabi+fPAcvsc3oDz0tLk+/KEBOh9G+r5dWs8+3QyIvsLfTj8jauC+VpuVvxP0KL+Be2s+8stOPw4jGj82MDs+sTGxv7qwC7+KTqc/cYNUP8sYlr6/LA+9paMVv9Hx0L+a0ms9fl7/vrhVbD972jU/diYgPVEJvb0IYgO9c7r+PmsTT7/Aqi6/0lw6vxCqWz+Z2fA+ATHdvwOpgz7cuFE+nBFVvubBOb5VmDu+qRLcvmN6Pr8kbL0/D74tvzB6Vb/9ZHC+yVizvkx1Rb+Yu06//3pIv0Jucj9mIye+yct4v+nuSr9jRZs+4Flav4jVAz+dbwI/eAttP2g9Lz/jm48//7guP3Ccnr883Ze/JvCDP2R8UL8cKz8/teZTPyJdfD+2LVi/QaI4vzeqXT+S5UW//NeKvwMikr2JwkQ+On/iPbNFIr4pdns+FYYBvdFI/TmIFgy+ydVAPlKZ+D1kOT+9uKOKvYkVSr4+ojC+d5RfvwOjIj3vx6M+d6yRvRmWWD0pZfG9NhF0vEyXIb5m9Cw+WNDdPQCKJL8Ja7g+0M1Iu0mTaLzeZIq9B4zivMfDvr1f9+49HPiDvqFNST5q9rY8s2bPvXw9sD2f7za97FRfPixrrL3LWlm8qVQoPRhsh70Pl5a9bleKva+W6D4KvlE+S4uzvgUmQT6sfcE+3orvvXdG6j1E/Nq+1qjVPUH4Sj4b1II7Yb4TPnZOxT7yNDG9Bw6PPp3N371vFgy/NzNFvgWRkj7sW5+85IKAvBivLT2AUPM9DwXZvLbzdT2Pj889z4MTOkrlLj2OpL49/Ta4PbJ2zL1ssJ48xNCDPNsrIj2Ue449fSrDPecEgT3j9Ai8HF+IvZFOrr1RKJY9HQACvRtpubwb7pa8rKkePirCzTx3jpY95ipHPNX/yL1EXiq9e19HvOSRAz+1Dzw/oTAiPyZ1Bj4WHue/SWiivzMzE8A=';

// Precomputed cos/sin table for 16 ArenaEngine wallRays angles
const RAY_COS = new Float32Array(16);
const RAY_SIN = new Float32Array(16);
for (let r = 0; r < 16; r++) {
  const ang = (r * TWO_PI) / 16;
  RAY_COS[r] = Math.cos(ang);
  RAY_SIN[r] = Math.sin(ang);
}

// Deterministic Mulberry32 PRNG + Box-Muller Gaussian
function makeRng(seed) {
  let s = (Number(seed) >>> 0) || 0x9e3779b9;
  let spare = 0;
  let hasSpare = false;
  return {
    next() {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    gaussian() {
      if (hasSpare) {
        hasSpare = false;
        return spare;
      }
      let u = 0;
      let v = 0;
      let s2 = 0;
      do {
        u = this.next() * 2 - 1;
        v = this.next() * 2 - 1;
        s2 = u * u + v * v;
      } while (s2 >= 1 || s2 === 0);
      const mul = Math.sqrt((-2.0 * Math.log(s2)) / s2);
      spare = v * mul;
      hasSpare = true;
      return u * mul;
    }
  };
}

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return 0;
  return v < lo ? lo : v > hi ? hi : v;
}

function wrapAngle(a) {
  if (!Number.isFinite(a)) return 0;
  while (a > Math.PI) a -= TWO_PI;
  while (a < -Math.PI) a += TWO_PI;
  return a;
}

function sigmoid(x) {
  if (x >= 16) return 0.99999988;
  if (x <= -16) return 0.00000012;
  return 1 / (1 + Math.exp(-x));
}

// Pure browser-safe Base64 <-> Float32Array codec (zero Node built-ins)
const B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const B64_LOOKUP = new Uint8Array(128);
for (let i = 0; i < B64_CHARS.length; i++) {
  B64_LOOKUP[B64_CHARS.charCodeAt(i)] = i;
}

function decodeFloat32Base64(b64, expectedLen) {
  if (!b64 || typeof b64 !== 'string') return null;
  let len = b64.length;
  while (len > 0 && b64.charCodeAt(len - 1) === 61) len--;
  const byteLen = (len * 3) >> 2;
  if (byteLen !== expectedLen * 4) return null;
  const bytes = new Uint8Array(byteLen);
  let p = 0;
  for (let i = 0; i < len; i += 4) {
    const c0 = B64_LOOKUP[b64.charCodeAt(i)];
    const c1 = B64_LOOKUP[b64.charCodeAt(i + 1)];
    const c2 = i + 2 < len ? B64_LOOKUP[b64.charCodeAt(i + 2)] : 0;
    const c3 = i + 3 < len ? B64_LOOKUP[b64.charCodeAt(i + 3)] : 0;
    bytes[p++] = (c0 << 2) | (c1 >> 4);
    if (p < byteLen) bytes[p++] = ((c1 & 15) << 4) | (c2 >> 2);
    if (p < byteLen) bytes[p++] = ((c2 & 3) << 6) | c3;
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(expectedLen);
  for (let i = 0; i < expectedLen; i++) {
    out[i] = dv.getFloat32(i * 4, true);
  }
  return out;
}

// Fast slab segment-vs-walls intersection test
function segmentHitsAnyWall(x1, y1, x2, y2, walls, pad = 0) {
  if (!walls || walls.length === 0) return false;
  const vx = x2 - x1;
  const vy = y2 - y1;
  const len = Math.hypot(vx, vy);
  if (len < 1e-5) return false;
  const dx = vx / len;
  const dy = vy / len;
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i];
    const rx0 = w.x - pad;
    const rx1 = w.x + w.w + pad;
    const ry0 = w.y - pad;
    const ry1 = w.y + w.h + pad;
    let tmin = 0;
    let tmax = len;
    if (Math.abs(dx) < 1e-9) {
      if (x1 < rx0 || x1 > rx1) continue;
    } else {
      const invD = 1 / dx;
      let t1 = (rx0 - x1) * invD;
      let t2 = (rx1 - x1) * invD;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) continue;
    }
    if (Math.abs(dy) < 1e-9) {
      if (y1 < ry0 || y1 > ry1) continue;
    } else {
      const invD = 1 / dy;
      let t1 = (ry0 - y1) * invD;
      let t2 = (ry1 - y1) * invD;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) continue;
    }
    if (tmin >= 0 && tmin <= len) return true;
  }
  return false;
}

function computeLeadAngle(sx, sy, ex, ey, evx, evy, arenaW, arenaH) {
  const dist = Math.hypot(ex - sx, ey - sy);
  let tFlight = clamp((dist - MUZZLE_DIST) / BULLET_SPEED, 0, 56);
  let px = clamp(ex + evx * tFlight, TANK_RADIUS, arenaW - TANK_RADIUS);
  let py = clamp(ey + evy * tFlight, TANK_RADIUS, arenaH - TANK_RADIUS);
  const dist2 = Math.hypot(px - sx, py - sy);
  tFlight = clamp((dist2 - MUZZLE_DIST) / BULLET_SPEED, 0, 56);
  px = clamp(ex + evx * tFlight, TANK_RADIUS, arenaW - TANK_RADIUS);
  py = clamp(ey + evy * tFlight, TANK_RADIUS, arenaH - TANK_RADIUS);
  return { angle: Math.atan2(py - sy, px - sx), px, py, dist };
}

function computeLeadAndAux(obs, outAux) {
  const self = obs.self;
  const enemy = obs.enemy;
  const walls = obs.walls || [];
  const arenaW = obs.arena ? obs.arena.width : 960;
  const arenaH = obs.arena ? obs.arena.height : 600;

  const lead = computeLeadAngle(self.x, self.y, enemy.x, enemy.y, enemy.vx, enemy.vy, arenaW, arenaH);
  const dist = enemy.distance !== undefined ? enemy.distance : lead.dist;
  const turretErrLead = wrapAngle(lead.angle - self.turretAngle);
  const directAngle = Math.atan2(enemy.y - self.y, enemy.x - self.x);
  const turretErrDirect = wrapAngle(directAngle - self.turretAngle);

  const muzzleX = self.x + Math.cos(self.turretAngle) * MUZZLE_DIST;
  const muzzleY = self.y + Math.sin(self.turretAngle) * MUZZLE_DIST;
  const checkDist = Math.min(dist, 560);
  const aimEndX = self.x + Math.cos(self.turretAngle) * checkDist;
  const aimEndY = self.y + Math.sin(self.turretAngle) * checkDist;
  const turretShotClear = !segmentHitsAnyWall(muzzleX, muzzleY, aimEndX, aimEndY, walls, 3.5);
  const leadShotClear = !segmentHitsAnyWall(self.x, self.y, lead.px, lead.py, walls, 3.0);

  // Top 2 genuinely threatening enemy bullets (not blocked by a wall)
  const eBullets = obs.enemyBullets || [];
  let b1 = null;
  let b1Score = -1e9;
  let b2 = null;
  let b2Score = -1e9;
  for (let i = 0; i < eBullets.length; i++) {
    const b = eBullets[i];
    if (b.dist > 520) continue;
    const movingAway = (b.x - self.x) * b.vx + (b.y - self.y) * b.vy > 0 && b.dist > TANK_RADIUS + 18;
    if (movingAway) continue;
    if (segmentHitsAnyWall(b.x, b.y, self.x, self.y, walls, 2.0)) continue;
    const threatBonus = b.headingTowardSelf ? 320 : 0;
    const score = threatBonus - b.timeToClosestApproach * 4.5 - b.closestApproachDist * 1.8 - b.dist * 0.25;
    if (score > b1Score) {
      b2 = b1;
      b2Score = b1Score;
      b1 = b;
      b1Score = score;
    } else if (score > b2Score) {
      b2 = b;
      b2Score = score;
    }
  }

  // Nearest tactical cover anchor (opposite side of closest wall from enemy)
  let bestCoverX = self.x;
  let bestCoverY = self.y;
  let bestCoverDist = 1e9;
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i];
    const ex = w.cx - enemy.x;
    const ey = w.cy - enemy.y;
    const elen = Math.hypot(ex, ey) || 1;
    const cx = clamp(w.cx + (ex / elen) * (w.w * 0.5 + 32), TANK_RADIUS + 12, arenaW - TANK_RADIUS - 12);
    const cy = clamp(w.cy + (ey / elen) * (w.h * 0.5 + 32), TANK_RADIUS + 12, arenaH - TANK_RADIUS - 12);
    const dSelf = Math.hypot(cx - self.x, cy - self.y);
    if (dSelf < bestCoverDist) {
      bestCoverDist = dSelf;
      bestCoverX = cx;
      bestCoverY = cy;
    }
  }

  outAux.dist = dist;
  outAux.leadAngle = lead.angle;
  outAux.turretErrLead = turretErrLead;
  outAux.turretErrDirect = turretErrDirect;
  outAux.turretShotClear = turretShotClear;
  outAux.leadShotClear = leadShotClear;
  outAux.b1 = b1;
  outAux.b2 = b2;
  outAux.coverX = bestCoverX;
  outAux.coverY = bestCoverY;
  outAux.coverDist = bestCoverDist;
}

function extractFeatures(obs, mem, outFeat, outAux) {
  computeLeadAndAux(obs, outAux);
  const self = obs.self;
  const enemy = obs.enemy;
  const arenaW = obs.arena ? obs.arena.width : 960;
  const arenaH = obs.arena ? obs.arena.height : 600;
  const cosH = Math.cos(-self.hullAngle);
  const sinH = Math.sin(-self.hullAngle);

  const eAxW = mem.initialized ? enemy.vx - mem.prevEnemyVx : 0;
  const eAyW = mem.initialized ? enemy.vy - mem.prevEnemyVy : 0;
  mem.prevEnemyVx = enemy.vx;
  mem.prevEnemyVy = enemy.vy;
  mem.initialized = true;

  let k = 0;
  // Group A: Self State (8)
  const selfHpRatio = self.hp / (self.maxHp || 100);
  const enemyHpRatio = enemy.hp / (enemy.maxHp || 100);
  outFeat[k++] = selfHpRatio;
  outFeat[k++] = selfHpRatio - enemyHpRatio;
  outFeat[k++] = clamp((self.vx * cosH - self.vy * sinH) / 10, -1.5, 1.5);
  outFeat[k++] = clamp((self.vx * sinH + self.vy * cosH) / 10, -1.5, 1.5);
  const canShoot = self.shootCooldown === 0 && self.activeBullets < (self.maxActiveBullets || 4);
  outFeat[k++] = canShoot ? 1.0 : -self.shootCooldown / (self.maxShootCooldown || 20);
  const canTackle = self.tackleCooldown === 0 && self.tackleTicksLeft === 0;
  outFeat[k++] = canTackle ? 1.0 : -self.tackleCooldown / (self.maxTackleCooldown || 75);
  outFeat[k++] = self.tackleTicksLeft / 13;
  outFeat[k++] = self.inCover ? 1.0 : -1.0;

  // Group B: Turret & Aiming Geometry (11)
  outFeat[k++] = Math.sin(outAux.turretErrLead);
  outFeat[k++] = Math.cos(outAux.turretErrLead);
  outFeat[k++] = clamp(outAux.turretErrLead / 0.25, -1, 1);
  outFeat[k++] = Math.sin(outAux.turretErrDirect);
  outFeat[k++] = enemy.hasLineOfSight ? 1.0 : -1.0;
  outFeat[k++] = outAux.turretShotClear ? 1.0 : -1.0;
  outFeat[k++] = outAux.leadShotClear ? 1.0 : -1.0;
  const relTurret = wrapAngle(self.turretAngle - self.hullAngle);
  outFeat[k++] = Math.sin(relTurret);
  outFeat[k++] = Math.cos(relTurret);
  outFeat[k++] = clamp(outAux.dist / 600, 0, 1.5);
  outFeat[k++] = clamp((190 - outAux.dist) / 190, -1, 1);

  // Group C: Enemy Kinematics & Threat State (8)
  outFeat[k++] = Math.sin(enemy.bearingToEnemy);
  outFeat[k++] = Math.cos(enemy.bearingToEnemy);
  outFeat[k++] = clamp((enemy.vx * cosH - enemy.vy * sinH) / 10, -1.5, 1.5);
  outFeat[k++] = clamp((enemy.vx * sinH + enemy.vy * cosH) / 10, -1.5, 1.5);
  outFeat[k++] = 1.0 - enemy.shootCooldown / (enemy.maxShootCooldown || 20);
  outFeat[k++] = enemy.tackleTicksLeft > 0
    ? 1.0
    : (enemy.tackleCooldown === 0 && outAux.dist < 210 ? 0.5 : 0.0);
  const enemyToSelfAngle = Math.atan2(self.y - enemy.y, self.x - enemy.x);
  outFeat[k++] = Math.cos(wrapAngle(enemyToSelfAngle - enemy.turretAngle));
  outFeat[k++] = enemy.inCover ? 1.0 : -1.0;

  // Group D: Top 2 Dangerous Incoming Enemy Bullets (12) + Primary Escape Vector (2)
  let escX = 0;
  let escY = 0;
  for (let bi = 0; bi < 2; bi++) {
    const b = bi === 0 ? outAux.b1 : outAux.b2;
    if (b) {
      outFeat[k++] = clamp(b.relX / 300, -1.5, 1.5);
      outFeat[k++] = clamp(b.relY / 300, -1.5, 1.5);
      outFeat[k++] = clamp(b.relVx / 12, -1.5, 1.5);
      outFeat[k++] = clamp(b.relVy / 12, -1.5, 1.5);
      const urg = b.headingTowardSelf ? clamp(1.0 - b.timeToClosestApproach / 42, 0.05, 1.0) : 0.0;
      outFeat[k++] = urg;
      const cross = b.relVx * (-b.relY) - b.relVy * (-b.relX);
      outFeat[k++] = clamp(cross / 650, -1, 1);

      if (bi === 0 && urg > 0) {
        const bSpd = Math.hypot(b.relVx, b.relVy) || 1;
        const px = -b.relVy / bSpd;
        const py = b.relVx / bSpd;
        const sideSign = cross >= 0 ? 1 : -1;
        const ex = px * sideSign;
        const ey = py * sideSign;
        // Bidirectional tank escape controls: forward/reverse sign + smooth shortest steering torque
        escX = ex * urg;
        escY = (ex >= 0 ? ey : -ey) * urg;
      }
    } else {
      outFeat[k++] = 0;
      outFeat[k++] = 0;
      outFeat[k++] = 0;
      outFeat[k++] = 0;
      outFeat[k++] = 0;
      outFeat[k++] = 0;
    }
  }
  outFeat[k++] = escX;
  outFeat[k++] = escY;

  // Group E: Wall Rays (8 sector-pooled), Open-Space Vector (2), Center/Zone (3), Nearest Cover (2)
  const rays = obs.wallRays;
  let openX = 0;
  let openY = 0;
  if (rays && rays.length >= 16) {
    for (let r = 0; r < 16; r++) {
      const rv = rays[r];
      openX += RAY_COS[r] * rv;
      openY += RAY_SIN[r] * rv;
    }
    for (let r = 0; r < 8; r++) {
      const idx = r * 2;
      const prev = (idx + 15) & 15;
      const next = (idx + 1) & 15;
      const m = Math.min(rays[idx], rays[prev] * 1.08, rays[next] * 1.08);
      outFeat[k++] = clamp(m * 2 - 1, -1, 1);
    }
    outFeat[k++] = clamp(openX / 4.0, -1, 1);
    outFeat[k++] = clamp(openY / 4.0, -1, 1);
  } else {
    for (let r = 0; r < 8; r++) outFeat[k++] = 1;
    outFeat[k++] = 0;
    outFeat[k++] = 0;
  }

  const toCx = arenaW * 0.5 - self.x;
  const toCy = arenaH * 0.5 - self.y;
  outFeat[k++] = clamp((toCx * cosH - toCy * sinH) / 480, -1, 1);
  outFeat[k++] = clamp((toCx * sinH + toCy * cosH) / 480, -1, 1);
  const distCenter = Math.hypot(toCx, toCy);
  const hazardR = obs.arena ? obs.arena.hazardRadius : 600;
  const suddenDeath = obs.arena && obs.arena.suddenDeathActive;
  outFeat[k++] = suddenDeath
    ? clamp((distCenter - hazardR + 90) / 140, -1, 1)
    : clamp(((obs.tick || 0) / (obs.maxTicks || 1500)) * 0.6 - 0.5, -1, 1);

  const covDx = outAux.coverX - self.x;
  const covDy = outAux.coverY - self.y;
  outFeat[k++] = clamp((covDx * cosH - covDy * sinH) / 260, -1, 1);
  outFeat[k++] = clamp((covDx * sinH + covDy * cosH) / 260, -1, 1);

  // Group F: Temporal Motion Context (4)
  outFeat[k++] = clamp((eAxW * cosH - eAyW * sinH) / 3.5, -1, 1);
  outFeat[k++] = clamp((eAxW * sinH + eAyW * cosH) / 3.5, -1, 1);
  outFeat[k++] = mem.prevThrottle;
  outFeat[k++] = mem.prevTurn;
}

// Ultra-fast flat-array forward pass: 60 -> 44 -> 32 (residual Softsign) -> 5 policy (+ optional 4 critic)
// Softsign(x) = x / (1 + |x|) is bounded in (-1, 1), algebraic (no exp/tanh in hidden layers),
// and has fat-tailed derivative (1 - |y|)^2 for faster gradient flow.
function forwardNet(weights, x, h1Out, h2Out, piOut, vOut) {
  for (let j = 0; j < H1_DIM; j++) {
    let sum = weights[OFF_B1 + j];
    const wIdx = OFF_W1 + j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) {
      sum += weights[wIdx + i] * x[i];
    }
    h1Out[j] = sum / (1 + (sum < 0 ? -sum : sum));
  }

  for (let j = 0; j < H2_DIM; j++) {
    let sum = weights[OFF_B2 + j];
    const wIdx = OFF_W2 + j * H1_DIM;
    for (let i = 0; i < H1_DIM; i++) {
      sum += weights[wIdx + i] * h1Out[i];
    }
    h2Out[j] = sum / (1 + (sum < 0 ? -sum : sum)) + 0.35 * h1Out[j];
  }

  for (let j = 0; j < ACT_DIM; j++) {
    let sum = weights[OFF_BP + j];
    const wIdx = OFF_WP + j * H2_DIM;
    for (let i = 0; i < H2_DIM; i++) {
      sum += weights[wIdx + i] * h2Out[i];
    }
    piOut[j] = sum;
  }

  if (vOut !== null) {
    for (let j = 0; j < VAL_DIM; j++) {
      let sum = weights[OFF_BV + j];
      const wIdx = OFF_WV + j * H2_DIM;
      for (let i = 0; i < H2_DIM; i++) {
        sum += weights[wIdx + i] * h2Out[i];
      }
      vOut[j] = sum;
    }
  }
}

// Curriculum sparring bots (used ONLY inside trainEpisode when opponentFn == null)
function createSparringBot(style, rng) {
  let strafeDir = rng.next() < 0.5 ? 1 : -1;
  let timer = 0;
  let stuckTicks = 0;
  let lastX = 0;
  let lastY = 0;
  let first = true;

  return function actSpar(obs) {
    const self = obs.self;
    const enemy = obs.enemy;
    timer++;

    if (first) {
      lastX = self.x;
      lastY = self.y;
      first = false;
    } else {
      const moved = Math.hypot(self.x - lastX, self.y - lastY);
      stuckTicks = moved < 0.6 ? stuckTicks + 1 : 0;
      lastX = self.x;
      lastY = self.y;
    }

    if (timer % 24 === 0 && rng.next() < 0.55) strafeDir = -strafeDir;

    if (style === 0) {
      const aimNoise = (rng.next() - 0.5) * 0.7;
      const err = wrapAngle(enemy.turretAngleToEnemy + aimNoise);
      const frontWall = obs.wallRays[0];
      return {
        throttle: frontWall < 0.16 ? -0.5 : 0.52,
        turn: frontWall < 0.2 ? strafeDir : clamp(enemy.bearingToEnemy * 0.7 + (rng.next() - 0.5) * 0.7, -1, 1),
        turretTurn: clamp(err * 1.8, -1, 1),
        shoot: enemy.hasLineOfSight && Math.abs(enemy.turretAngleToEnemy) < 0.30 && rng.next() < 0.25,
        tackle: false
      };
    }

    const dist = enemy.distance;
    const tLead = clamp((dist - MUZZLE_DIST) / BULLET_SPEED, 0, 50);
    const leadMul = style === 1 ? 0.75 : 0.96;
    const lx = enemy.x + enemy.vx * tLead * leadMul;
    const ly = enemy.y + enemy.vy * tLead * leadMul;
    const leadErr = wrapAngle(Math.atan2(ly - self.y, lx - self.x) - self.turretAngle);
    const aimTol = style === 1 ? 0.17 : 0.11;
    const turretTurn = clamp(leadErr / 0.13, -1, 1);

    let dodgeTurn = null;
    let dodgeThrottle = null;
    let emergencyTackle = false;
    const eBullets = obs.enemyBullets;
    if (eBullets && eBullets.length > 0) {
      for (let i = 0; i < eBullets.length; i++) {
        const b = eBullets[i];
        if (b.headingTowardSelf && b.timeToClosestApproach < 23 && !segmentHitsAnyWall(b.x, b.y, self.x, self.y, obs.walls, 2)) {
          const perpAngle = Math.atan2(b.vy, b.vx) + Math.PI * 0.5 * strafeDir;
          const err = wrapAngle(perpAngle - self.hullAngle);
          if (Math.abs(err) > Math.PI * 0.5) {
            dodgeTurn = clamp(wrapAngle(err + Math.PI) * 3, -1, 1);
            dodgeThrottle = -1;
          } else {
            dodgeTurn = clamp(err * 3, -1, 1);
            dodgeThrottle = 1;
          }
          if (b.timeToClosestApproach < 10 && b.closestApproachDist < 23 && style >= 2) {
            emergencyTackle = true;
          }
          break;
        }
      }
    }

    let throttle = 0.8;
    let turn = 0;
    let tackle = emergencyTackle;

    if (dodgeTurn !== null) {
      turn = dodgeTurn;
      throttle = dodgeThrottle;
    } else if (style === 2) {
      const desired = enemy.bearingToEnemy + (dist > 190 ? 0.25 * strafeDir : 0);
      turn = clamp(desired * 3.0, -1, 1);
      throttle = Math.abs(enemy.bearingToEnemy) > 1.7 ? -0.7 : 1.0;
      if (dist < 165 && enemy.hasLineOfSight && Math.abs(enemy.bearingToEnemy) < 0.32 && self.tackleCooldown === 0) {
        tackle = true;
      }
    } else if (style === 3) {
      if (self.shootCooldown > 5 && !self.inCover && dist < 420) {
        const perp = wrapAngle(enemy.bearingToEnemy + Math.PI * 0.5 * strafeDir);
        turn = clamp(perp * 2.5, -1, 1);
        throttle = 0.85;
      } else {
        const desired = wrapAngle(enemy.bearingToEnemy + (dist < 240 ? Math.PI * 0.65 * strafeDir : Math.PI * 0.35 * strafeDir));
        turn = clamp(desired * 2.5, -1, 1);
        throttle = dist < 170 ? -0.7 : 0.85;
      }
    } else {
      const orbitOffset = dist > 320 ? 0.45 : dist < 170 ? 1.7 : 1.2;
      const desired = wrapAngle(enemy.bearingToEnemy + orbitOffset * strafeDir);
      turn = clamp(desired * 2.6, -1, 1);
      throttle = 0.85;
    }

    const rF = obs.wallRays[0];
    const rFL = obs.wallRays[14];
    const rFR = obs.wallRays[2];
    if (rF < 0.14 || stuckTicks > 6) {
      throttle = rF < 0.1 ? -0.8 : 0.45;
      turn = rFR > rFL ? 1.0 : -1.0;
    }

    if (obs.arena && obs.arena.suddenDeathActive) {
      const toC = Math.atan2(obs.arena.height * 0.5 - self.y, obs.arena.width * 0.5 - self.x);
      const distC = Math.hypot(obs.arena.width * 0.5 - self.x, obs.arena.height * 0.5 - self.y);
      if (distC > obs.arena.hazardRadius - 55) {
        turn = clamp(wrapAngle(toC - self.hullAngle) * 3, -1, 1);
        throttle = 1.0;
      }
    }

    const muzzleX = self.x + Math.cos(self.turretAngle) * MUZZLE_DIST;
    const muzzleY = self.y + Math.sin(self.turretAngle) * MUZZLE_DIST;
    const clearShot = enemy.hasLineOfSight && !segmentHitsAnyWall(muzzleX, muzzleY, enemy.x, enemy.y, obs.walls, 3);
    const shoot = clearShot && Math.abs(leadErr) < aimTol && self.shootCooldown === 0;

    return { throttle, turn, turretTurn, shoot, tackle };
  };
}

export function createTankAgent() {
  const weights = new Float32Array(PARAM_COUNT);
  let episodesTrained = 0;

  // Adam optimizer buffers
  const grad = new Float32Array(PARAM_COUNT);
  const adamM = new Float32Array(PARAM_COUNT);
  const adamV = new Float32Array(PARAM_COUNT);
  let adamStep = 0;

  // Reusable scratch buffers (zero GC in act())
  const featBuf = new Float32Array(INPUT_DIM);
  const h1Buf = new Float32Array(H1_DIM);
  const h2Buf = new Float32Array(H2_DIM);
  const piBuf = new Float32Array(ACT_DIM);
  const vBuf = new Float32Array(VAL_DIM);
  const auxBuf = {
    dist: 0, leadAngle: 0, turretErrLead: 0, turretErrDirect: 0,
    turretShotClear: false, leadShotClear: false,
    b1: null, b2: null, coverX: 0, coverY: 0, coverDist: 0
  };

  // Opponent snapshot buffers
  const oppFeatBuf = new Float32Array(INPUT_DIM);
  const oppH1Buf = new Float32Array(H1_DIM);
  const oppH2Buf = new Float32Array(H2_DIM);
  const oppPiBuf = new Float32Array(ACT_DIM);
  const oppAuxBuf = {
    dist: 0, leadAngle: 0, turretErrLead: 0, turretErrDirect: 0,
    turretShotClear: false, leadShotClear: false,
    b1: null, b2: null, coverX: 0, coverY: 0, coverDist: 0
  };

  // Backprop scratch buffers
  const dh2Buf = new Float32Array(H2_DIM);
  const dh1Buf = new Float32Array(H1_DIM);
  const preH2Buf = new Float32Array(H2_DIM);
  const dPiBuf = new Float32Array(ACT_DIM);
  const dVBuf = new Float32Array(VAL_DIM);

  // Per-match temporal memory (reset in resetMatch, never resets weights)
  const mem = { initialized: false, prevEnemyVx: 0, prevEnemyVy: 0, prevThrottle: 0, prevTurn: 0 };
  const oppMem = { initialized: false, prevEnemyVx: 0, prevEnemyVy: 0, prevThrottle: 0, prevTurn: 0 };

  // Pre-allocated trajectory storage
  const trajFeat = new Float32Array(MAX_TRAJ * INPUT_DIM);
  const trajAct = new Float32Array(MAX_TRAJ * ACT_DIM);
  const trajOldLogpMove = new Float32Array(MAX_TRAJ);
  const trajOldLogpAim = new Float32Array(MAX_TRAJ);
  const trajOldLogpShoot = new Float32Array(MAX_TRAJ);
  const trajOldLogpTackle = new Float32Array(MAX_TRAJ);
  const trajCanShoot = new Uint8Array(MAX_TRAJ);
  const trajCanTackle = new Uint8Array(MAX_TRAJ);
  const trajEventFlag = new Uint8Array(MAX_TRAJ);
  const trajRewMove = new Float32Array(MAX_TRAJ);
  const trajRewAim = new Float32Array(MAX_TRAJ);
  const trajRewShoot = new Float32Array(MAX_TRAJ);
  const trajRewTackle = new Float32Array(MAX_TRAJ);
  const trajValMove = new Float32Array(MAX_TRAJ);
  const trajValAim = new Float32Array(MAX_TRAJ);
  const trajValShoot = new Float32Array(MAX_TRAJ);
  const trajValTackle = new Float32Array(MAX_TRAJ);
  const trajAdvMove = new Float32Array(MAX_TRAJ);
  const trajAdvAim = new Float32Array(MAX_TRAJ);
  const trajAdvShoot = new Float32Array(MAX_TRAJ);
  const trajAdvTackle = new Float32Array(MAX_TRAJ);
  const trajRetMove = new Float32Array(MAX_TRAJ);
  const trajRetAim = new Float32Array(MAX_TRAJ);
  const trajRetShoot = new Float32Array(MAX_TRAJ);
  const trajRetTackle = new Float32Array(MAX_TRAJ);
  const sampleIndices = new Int32Array(PPO_MAX_SAMPLES);
  const chosenBuf = new Uint8Array(MAX_TRAJ);

  // Self-play checkpoint league
  const MAX_SNAPSHOTS = 8;
  const snapshots = [];

  let trainRng = makeRng(20260401);

  function resetMatch() {
    mem.initialized = false;
    mem.prevEnemyVx = 0;
    mem.prevEnemyVy = 0;
    mem.prevThrottle = 0;
    mem.prevTurn = 0;
  }

  function resetWeights(seed = Date.now()) {
    const rng = makeRng(seed);
    trainRng = makeRng((Number(seed) ^ 0x5bf03635) >>> 0);

    const s1 = Math.sqrt(2.0 / (INPUT_DIM + H1_DIM));
    for (let i = 0; i < LEN_W1; i++) weights[OFF_W1 + i] = rng.gaussian() * s1;
    for (let i = 0; i < LEN_B1; i++) weights[OFF_B1 + i] = 0;

    const s2 = Math.sqrt(2.0 / (H1_DIM + H2_DIM));
    for (let i = 0; i < LEN_W2; i++) weights[OFF_W2 + i] = rng.gaussian() * s2;
    for (let i = 0; i < LEN_B2; i++) weights[OFF_B2 + i] = 0;

    const sp = 0.06;
    for (let i = 0; i < LEN_WP; i++) weights[OFF_WP + i] = rng.gaussian() * sp;
    for (let i = 0; i < LEN_BP; i++) weights[OFF_BP + i] = 0;
    weights[OFF_BP + 4] = -0.45;

    const sv = 0.08;
    for (let i = 0; i < LEN_WV; i++) weights[OFF_WV + i] = rng.gaussian() * sv;
    for (let i = 0; i < LEN_BV; i++) weights[OFF_BV + i] = 0;

    weights[OFF_LOGSTD + 0] = -0.58;
    weights[OFF_LOGSTD + 1] = -0.58;
    weights[OFF_LOGSTD + 2] = -0.82;

    adamM.fill(0);
    adamV.fill(0);
    adamStep = 0;
    episodesTrained = 0;
    snapshots.length = 0;
    resetMatch();
  }

  const loaded = decodeFloat32Base64(PRETRAINED_WEIGHTS_B64, PARAM_COUNT);
  if (loaded) {
    weights.set(loaded);
    episodesTrained = PRETRAINED_EPISODES;
    resetMatch();
  } else {
    resetWeights(42);
  }

  function act(obs) {
    extractFeatures(obs, mem, featBuf, auxBuf);
    forwardNet(weights, featBuf, h1Buf, h2Buf, piBuf, null);

    const throttle = clamp(Math.tanh(piBuf[0]), -1, 1);
    const turn = clamp(Math.tanh(piBuf[1]), -1, 1);
    const turretTurn = clamp(Math.tanh(piBuf[2]), -1, 1);
    const shoot = sigmoid(piBuf[3]) > 0.5;
    const tackle = sigmoid(piBuf[4]) > 0.5;

    mem.prevThrottle = throttle;
    mem.prevTurn = turn;

    return { throttle, turn, turretTurn, shoot, tackle };
  }

  function makeSnapshotOpponent(snapWeights, noiseStd) {
    oppMem.initialized = false;
    oppMem.prevEnemyVx = 0;
    oppMem.prevEnemyVy = 0;
    oppMem.prevThrottle = 0;
    oppMem.prevTurn = 0;
    return function actSnap(obs) {
      extractFeatures(obs, oppMem, oppFeatBuf, oppAuxBuf);
      forwardNet(snapWeights, oppFeatBuf, oppH1Buf, oppH2Buf, oppPiBuf, null);
      const n0 = noiseStd > 0 ? trainRng.gaussian() * noiseStd : 0;
      const n1 = noiseStd > 0 ? trainRng.gaussian() * noiseStd : 0;
      const n2 = noiseStd > 0 ? trainRng.gaussian() * noiseStd : 0;
      const throttle = clamp(Math.tanh(oppPiBuf[0]) + n0, -1, 1);
      const turn = clamp(Math.tanh(oppPiBuf[1]) + n1, -1, 1);
      const turretTurn = clamp(Math.tanh(oppPiBuf[2]) + n2, -1, 1);
      const shoot = sigmoid(oppPiBuf[3]) > (noiseStd > 0 ? trainRng.next() : 0.5);
      const tackle = sigmoid(oppPiBuf[4]) > (noiseStd > 0 ? trainRng.next() : 0.5);
      oppMem.prevThrottle = throttle;
      oppMem.prevTurn = turn;
      return { throttle, turn, turretTurn, shoot, tackle };
    };
  }

  function selectCurriculumOpponent(episodeIndex, totalEpisodes) {
    const progress = totalEpisodes > 0 ? clamp(episodeIndex / totalEpisodes, 0, 1) : 0.5;
    const r = trainRng.next();

    if (progress < 0.22) {
      if (r < 0.65) return createSparringBot(0, trainRng);
      if (r < 0.88) return createSparringBot(1, trainRng);
      return createSparringBot(2, trainRng);
    }
    if (progress < 0.62) {
      if (snapshots.length > 0 && r < 0.22) {
        const idx = Math.floor(trainRng.next() * snapshots.length);
        return makeSnapshotOpponent(snapshots[idx], 0.10);
      }
      if (r < 0.52) return createSparringBot(1, trainRng);
      if (r < 0.78) return createSparringBot(2, trainRng);
      if (r < 0.95) return createSparringBot(3, trainRng);
      return createSparringBot(0, trainRng);
    }
    if (snapshots.length > 0 && r < 0.35) {
      const idx = r < 0.18 ? snapshots.length - 1 : Math.floor(trainRng.next() * snapshots.length);
      return makeSnapshotOpponent(snapshots[idx], 0.06);
    }
    if (r < 0.58) return createSparringBot(1, trainRng);
    if (r < 0.80) return createSparringBot(2, trainRng);
    return createSparringBot(3, trainRng);
  }

  function normalizeAdvantage(adv, T) {
    let mean = 0;
    for (let t = 0; t < T; t++) mean += adv[t];
    mean /= Math.max(1, T);
    let v = 0;
    for (let t = 0; t < T; t++) {
      const d = adv[t] - mean;
      v += d * d;
    }
    const invStd = 1 / (Math.sqrt(v / Math.max(1, T)) + 1e-6);
    for (let t = 0; t < T; t++) {
      adv[t] = clamp((adv[t] - mean) * invStd, -4, 4);
    }
  }

  function trainEpisode(ArenaEngine, episodeIndex = 0, totalEpisodes = 500, opponentFn = null) {
    const progress = totalEpisodes > 0 ? clamp(episodeIndex / totalEpisodes, 0, 1) : 0.5;
    const epSeed = ((episodeIndex + 1) * 2654435761 + episodesTrained * 97531) >>> 0;
    const maxEpTicks = (progress >= 0.88 || (episodeIndex % 12 === 0 && progress >= 0.45)) ? 1260 : 540;
    const engine = new ArenaEngine({ seed: epSeed, maxTicks: maxEpTicks });

    // Alternate Tank 0 (left) and Tank 1 (right) spawns for perfect symmetry
    const selfId = (episodesTrained + episodeIndex) & 1;
    const oppId = 1 - selfId;

    const oppAct = typeof opponentFn === 'function'
      ? opponentFn
      : selectCurriculumOpponent(episodeIndex, totalEpisodes);

    resetMatch();

    const std0 = Math.exp(clamp(weights[OFF_LOGSTD + 0], -2.1, -0.30));
    const std1 = Math.exp(clamp(weights[OFF_LOGSTD + 1], -2.1, -0.30));
    const std2 = Math.exp(clamp(weights[OFF_LOGSTD + 2], -2.3, -0.45));
    const invVar0 = 1 / (std0 * std0);
    const invVar1 = 1 / (std1 * std1);
    const invVar2 = 1 / (std2 * std2);
    const logStdSumMove = Math.log(std0) + Math.log(std1);
    const logStdAim = Math.log(std2);

    const shapingScale = 1.0 - 0.30 * progress;
    const arenaW = engine.width || 960;
    const arenaH = engine.height || 600;

    let T = 0;
    let totalShapedReward = 0;
    let prevSelfDmgDealt = 0;
    let prevSelfDmgTaken = 0;
    let prevDodges = 0;
    let prevTacklesHit = 0;
    let prevShotsHit = 0;

    while (!engine.done && T < MAX_TRAJ) {
      const obsSelf = engine.getObservation(selfId);
      const obsOpp = engine.getObservation(oppId);

      extractFeatures(obsSelf, mem, featBuf, auxBuf);
      forwardNet(weights, featBuf, h1Buf, h2Buf, piBuf, vBuf);

      const m0 = Math.tanh(piBuf[0]);
      const m1 = Math.tanh(piBuf[1]);
      const m2 = Math.tanh(piBuf[2]);
      const pShoot = sigmoid(piBuf[3]);
      const pTackle = sigmoid(piBuf[4]);

      const a0 = clamp(m0 + std0 * trainRng.gaussian(), -1, 1);
      const a1 = clamp(m1 + std1 * trainRng.gaussian(), -1, 1);
      const a2 = clamp(m2 + std2 * trainRng.gaussian(), -1, 1);
      const aShoot = trainRng.next() < pShoot ? 1 : 0;
      const aTackle = trainRng.next() < pTackle ? 1 : 0;

      const s = obsSelf.self;
      const canShoot = s.shootCooldown === 0 && s.activeBullets < (s.maxActiveBullets || 4) ? 1 : 0;
      const canTackle = s.tackleCooldown === 0 && s.tackleTicksLeft === 0 ? 1 : 0;

      const preX = s.x;
      const preY = s.y;
      const preErrLead = Math.abs(auxBuf.turretErrLead);
      const preShotClear = auxBuf.turretShotClear;
      const preLOS = obsSelf.enemy.hasLineOfSight;
      const preDist = auxBuf.dist;
      const preBearing = obsSelf.enemy.bearingToEnemy;
      const preCoverX = auxBuf.coverX;
      const preCoverY = auxBuf.coverY;
      const preCoverDist = auxBuf.coverDist;
      const preThreat = auxBuf.b1;
      const preThreatActive = !!(preThreat && preThreat.headingTowardSelf && preThreat.timeToClosestApproach < 36);
      const preThreatX = preThreatActive ? preThreat.x : 0;
      const preThreatY = preThreatActive ? preThreat.y : 0;
      const preThreatVx = preThreatActive ? preThreat.vx : 0;
      const preThreatVy = preThreatActive ? preThreat.vy : 0;
      const preThreatClosest = preThreatActive ? preThreat.closestApproachDist : 0;
      const preThreatTca = preThreatActive ? preThreat.timeToClosestApproach : 99;
      const preMinRay = Math.min(
        obsSelf.wallRays[0], obsSelf.wallRays[4],
        obsSelf.wallRays[8], obsSelf.wallRays[12]
      );

      const d0 = a0 - m0;
      const d1 = a1 - m1;
      const d2 = a2 - m2;
      const logpMove = -0.5 * (d0 * d0 * invVar0 + d1 * d1 * invVar1) - logStdSumMove;
      const logpAim = -0.5 * (d2 * d2 * invVar2) - logStdAim;
      const logpShoot = canShoot ? Math.log(aShoot ? pShoot : 1 - pShoot) : 0;
      const logpTackle = canTackle ? Math.log(aTackle ? pTackle : 1 - pTackle) : 0;

      const fOff = T * INPUT_DIM;
      for (let i = 0; i < INPUT_DIM; i++) trajFeat[fOff + i] = featBuf[i];
      const aOff = T * ACT_DIM;
      trajAct[aOff + 0] = a0;
      trajAct[aOff + 1] = a1;
      trajAct[aOff + 2] = a2;
      trajAct[aOff + 3] = aShoot;
      trajAct[aOff + 4] = aTackle;
      trajOldLogpMove[T] = logpMove;
      trajOldLogpAim[T] = logpAim;
      trajOldLogpShoot[T] = logpShoot;
      trajOldLogpTackle[T] = logpTackle;
      trajCanShoot[T] = canShoot;
      trajCanTackle[T] = canTackle;
      trajValMove[T] = vBuf[0];
      trajValAim[T] = vBuf[1];
      trajValShoot[T] = vBuf[2];
      trajValTackle[T] = vBuf[3];

      const selfAction = {
        throttle: a0,
        turn: a1,
        turretTurn: a2,
        shoot: aShoot === 1,
        tackle: aTackle === 1
      };
      mem.prevThrottle = a0;
      mem.prevTurn = a1;

      const oppAction = oppAct(obsOpp) || {};
      let stepRes;
      let stepsRun = 0;
      for (let rep = 0; rep < TRAIN_FRAME_SKIP && !engine.done; rep++) {
        stepRes = selfId === 0
          ? engine.step(selfAction, oppAction)
          : engine.step(oppAction, selfAction);
        stepsRun++;
      }

      const selfTank = engine.tanks[selfId];
      const enemyTank = engine.tanks[oppId];
      const st = selfTank.stats;

      const dDmgDealt = st.damageDealt - prevSelfDmgDealt;
      const dDmgTaken = st.damageTaken - prevSelfDmgTaken;
      const dDodges = st.dodges - prevDodges;
      const dTacklesHit = st.tacklesHit - prevTacklesHit;
      const dShotsHit = st.shotsHit - prevShotsHit;

      prevSelfDmgDealt = st.damageDealt;
      prevSelfDmgTaken = st.damageTaken;
      prevDodges = st.dodges;
      prevTacklesHit = st.tacklesHit;
      prevShotsHit = st.shotsHit;

      let rMove = 0;
      let rAim = 0;
      let rShoot = 0;
      let rTackle = 0;
      let isEvent = 0;

      // Stream 1: Turret Aiming
      const postLead = computeLeadAngle(
        selfTank.x, selfTank.y, enemyTank.x, enemyTank.y, enemyTank.vx, enemyTank.vy, arenaW, arenaH
      );
      const postErrLead = Math.abs(wrapAngle(postLead.angle - selfTank.turretAngle));
      const aimDelta = preErrLead - postErrLead;
      rAim += aimDelta * 6.5 + (postErrLead < 0.09 ? 0.42 : postErrLead < 0.18 ? 0.15 : -postErrLead * 0.16);
      if (dShotsHit > 0) {
        rAim += dShotsHit * 0.7;
        isEvent = 1;
      }

      // Stream 2: Trigger Discipline
      if (dShotsHit > 0) {
        rShoot += dShotsHit * 4.5;
        isEvent = 1;
      }
      if (canShoot) {
        if (aShoot === 1) {
          isEvent = 1;
          if (preShotClear && preLOS) {
            if (preErrLead < 0.12) rShoot += shapingScale * 1.25;
            else if (preErrLead < 0.24) rShoot += shapingScale * 0.40;
            else rShoot -= shapingScale * 0.90;
          } else if (!preShotClear) {
            rShoot -= shapingScale * 1.15;
          } else {
            rShoot -= shapingScale * 0.55;
          }
        } else {
          if (preShotClear && preLOS && preErrLead < 0.11) {
            rShoot -= shapingScale * 0.50;
          } else if (!preShotClear || preErrLead > 0.26) {
            rShoot += shapingScale * 0.18;
          }
        }
      }

      // Stream 4: Ramming Tackle & Emergency Dodge Dash
      if (dTacklesHit > 0) {
        rTackle += dTacklesHit * 6.5;
        rMove += dTacklesHit * 3.8;
        isEvent = 1;
      }
      if (canTackle) {
        const moveSign = a0 < -0.35 ? -1 : 1;
        const alignedRam = moveSign > 0
          ? Math.abs(preBearing) < 0.44
          : Math.abs(wrapAngle(preBearing - Math.PI)) < 0.44;
        const ramOpp = preDist < 195 && preLOS && alignedRam;
        const dodgeOpp = preThreatActive && preThreatTca < 14 && preThreatClosest < 26;
        if (aTackle === 1) {
          isEvent = 1;
          if (ramOpp) rTackle += shapingScale * 2.1;
          else if (dodgeOpp) rTackle += shapingScale * 1.5;
          else rTackle -= shapingScale * 0.75;
        } else {
          if (ramOpp) rTackle -= shapingScale * 1.1;
          else if (dodgeOpp) rTackle -= shapingScale * 0.65;
          else rTackle += shapingScale * 0.06;
        }
      }

      // Stream 3: Chassis Movement, Dodging, Cover, Winning
      if (dDmgDealt > 0) {
        rMove += dDmgDealt * 0.15;
        isEvent = 1;
      }
      if (dDmgTaken > 0) {
        rMove -= dDmgTaken * 0.20;
        isEvent = 1;
      }
      if (dDodges > 0) {
        rMove += dDodges * 2.6;
        isEvent = 1;
      }

      if (preThreatActive) {
        isEvent = 1;
        const bx = (preThreatX + preThreatVx * stepsRun) - selfTank.x;
        const by = (preThreatY + preThreatVy * stepsRun) - selfTank.y;
        const rvx = preThreatVx - selfTank.vx;
        const rvy = preThreatVy - selfTank.vy;
        const rvSq = rvx * rvx + rvy * rvy;
        const tca2 = rvSq > 1e-6 ? clamp(-(bx * rvx + by * rvy) / rvSq, 0, 80) : 0;
        const postClosest = Math.hypot(bx + rvx * tca2, by + rvy * tca2);
        const deltaClear = clamp(postClosest - preThreatClosest, -7, 7);
        const urgWeight = preThreatTca < 24 ? 0.48 : 0.28;
        rMove += shapingScale * deltaClear * urgWeight;
      }

      const moved = Math.hypot(selfTank.x - preX, selfTank.y - preY);
      const postDist = Math.hypot(enemyTank.x - selfTank.x, enemyTank.y - selfTank.y);
      if (preMinRay < 0.11 && moved < 1.6) {
        rMove -= shapingScale * 0.28;
      } else if (moved > 2.6) {
        if (preLOS && preDist > 120 && preDist < 380) {
          const ex = enemyTank.x - selfTank.x;
          const ey = enemyTank.y - selfTank.y;
          const elen = Math.hypot(ex, ey) || 1;
          const latSpeed = Math.abs((selfTank.vx * ey - selfTank.vy * ex) / elen);
          rMove += shapingScale * clamp(latSpeed / 4.2, 0, 1) * 0.085;
        } else {
          rMove += shapingScale * 0.025;
        }
      }

      // Active combat spacing: push into effective 160-300 px dueling range, penalize far camping
      if (!preThreatActive || preThreatTca > 22) {
        if (preDist > 300) {
          rMove += shapingScale * clamp(preDist - postDist, -7, 7) * 0.065;
          if (preDist > 450) rMove -= shapingScale * 0.04;
        } else if (preDist < 125 && !canTackle) {
          rMove += shapingScale * clamp(postDist - preDist, -7, 7) * 0.035;
        } else if (canTackle && preDist < 225 && preDist > 110) {
          rMove += shapingScale * clamp(preDist - postDist, -7, 7) * 0.045;
        }
      }

      // Tactical cover only at real fighting range (< 390 px), never corner-camping across the map
      const wantCover = preDist < 390 && (selfTank.shootCooldown > 5 || selfTank.hp < enemyTank.hp - 18 || preThreatActive);
      if (wantCover) {
        if (selfTank.inCover) {
          rMove += shapingScale * 0.09;
        } else if (preCoverDist < 200) {
          const postCoverDist = Math.hypot(preCoverX - selfTank.x, preCoverY - selfTank.y);
          rMove += shapingScale * clamp(preCoverDist - postCoverDist, -7, 7) * 0.025;
        }
      } else if (canShoot && preLOS && preDist > 115 && preDist < 360) {
        rMove += shapingScale * 0.06;
      }

      if (engine.tick > 1060) {
        const cx = arenaW * 0.5;
        const cy = arenaH * 0.5;
        const preC = Math.hypot(preX - cx, preY - cy);
        const postC = Math.hypot(selfTank.x - cx, selfTank.y - cy);
        if (postC > engine.hazardRadius - 35) {
          rMove -= 0.45;
          rMove += clamp(preC - postC, -8, 8) * 0.18;
        }
      }

      if (stepRes.done) {
        isEvent = 1;
        if (stepRes.winner === selfId) {
          const winBonus = 10.0 + (selfTank.hp / 100) * 3.0;
          rMove += winBonus;
          rShoot += 2.5;
          rTackle += 1.5;
        } else if (stepRes.winner === oppId) {
          rMove -= 10.0;
          rShoot -= 2.5;
        } else {
          rMove -= 2.0;
        }
      }

      trajRewMove[T] = rMove;
      trajRewAim[T] = rAim;
      trajRewShoot[T] = rShoot;
      trajRewTackle[T] = rTackle;
      trajEventFlag[T] = isEvent;
      totalShapedReward += rMove + 0.3 * rShoot + 0.2 * rAim + 0.25 * rTackle;
      T++;
    }

    // 2. Compute 4-Stream Decomposed GAE Advantages & Returns
    let gaeM = 0;
    let gaeA = 0;
    let gaeS = 0;
    let gaeK = 0;
    for (let t = T - 1; t >= 0; t--) {
      const nextVM = t + 1 < T ? trajValMove[t + 1] : 0;
      const nextVA = t + 1 < T ? trajValAim[t + 1] : 0;
      const nextVS = t + 1 < T ? trajValShoot[t + 1] : 0;
      const nextVK = t + 1 < T ? trajValTackle[t + 1] : 0;

      const deltaM = trajRewMove[t] + 0.96 * nextVM - trajValMove[t];
      const deltaA = trajRewAim[t] + 0.55 * nextVA - trajValAim[t];
      const deltaS = trajRewShoot[t] + 0.90 * nextVS - trajValShoot[t];
      const deltaK = trajRewTackle[t] + 0.86 * nextVK - trajValTackle[t];

      gaeM = deltaM + 0.96 * 0.92 * gaeM;
      gaeA = deltaA + 0.55 * 0.75 * gaeA;
      gaeS = deltaS + 0.90 * 0.90 * gaeS;
      gaeK = deltaK + 0.86 * 0.85 * gaeK;

      trajAdvMove[t] = gaeM;
      trajAdvAim[t] = gaeA;
      trajAdvShoot[t] = gaeS;
      trajAdvTackle[t] = gaeK;

      trajRetMove[t] = gaeM + trajValMove[t];
      trajRetAim[t] = gaeA + trajValAim[t];
      trajRetShoot[t] = gaeS + trajValShoot[t];
      trajRetTackle[t] = gaeK + trajValTackle[t];
    }

    normalizeAdvantage(trajAdvMove, T);
    normalizeAdvantage(trajAdvAim, T);
    normalizeAdvantage(trajAdvShoot, T);
    normalizeAdvantage(trajAdvTackle, T);

    // 3. Select up to PPO_MAX_SAMPLES transitions (uniform + combat events)
    let M = 0;
    if (T <= PPO_MAX_SAMPLES) {
      for (let t = 0; t < T; t++) sampleIndices[M++] = t;
    } else {
      chosenBuf.fill(0, 0, T);
      const uniformQuota = PPO_MAX_SAMPLES >> 1;
      const step = T / uniformQuota;
      let cursor = 0;
      for (let i = 0; i < uniformQuota; i++) {
        const idx = Math.min(T - 1, Math.floor(cursor));
        if (!chosenBuf[idx]) {
          chosenBuf[idx] = 1;
          sampleIndices[M++] = idx;
        }
        cursor += step;
      }
      let eventCount = 0;
      for (let t = 0; t < T; t++) {
        if (trajEventFlag[t] && !chosenBuf[t]) eventCount++;
      }
      const rem = PPO_MAX_SAMPLES - M;
      if (eventCount > 0 && rem > 0) {
        const eStep = Math.max(1, eventCount / rem);
        let eAcc = 0;
        let seen = 0;
        for (let t = 0; t < T && M < PPO_MAX_SAMPLES; t++) {
          if (trajEventFlag[t] && !chosenBuf[t]) {
            if (seen >= eAcc) {
              chosenBuf[t] = 1;
              sampleIndices[M++] = t;
              eAcc += eStep;
            }
            seen++;
          }
        }
      }
      for (let t = 0; t < T && M < PPO_MAX_SAMPLES; t += 2) {
        if (!chosenBuf[t]) {
          chosenBuf[t] = 1;
          sampleIndices[M++] = t;
        }
      }
    }

    // 4. Clipped PPO Update (2 epochs x mini-batches of 48) with Cosine-Decayed Adam + KL Guard
    const ppoEpochs = 2;
    const batchSize = 48;
    const clipEps = 0.2;
    const entCoef = 0.009 * (1 - 0.70 * progress);
    const valCoef = 0.22;
    const cosDecay = 0.5 * (1 + Math.cos(Math.PI * progress));
    const lr = 0.00035 + 0.0033 * cosDecay;
    const beta1 = 0.9;
    const beta2 = 0.999;

    let totalLoss = 0;
    let lossCount = 0;

    for (let ep = 0; ep < ppoEpochs; ep++) {
      let epochKlSum = 0;
      let epochKlCount = 0;
      for (let i = M - 1; i > 0; i--) {
        const j = Math.floor(trainRng.next() * (i + 1));
        const tmp = sampleIndices[i];
        sampleIndices[i] = sampleIndices[j];
        sampleIndices[j] = tmp;
      }

      for (let bStart = 0; bStart < M; bStart += batchSize) {
        const bEnd = Math.min(M, bStart + batchSize);
        const bLen = bEnd - bStart;
        if (bLen === 0) continue;

        grad.fill(0);
        const invB = 1 / bLen;

        const curStd0 = Math.exp(clamp(weights[OFF_LOGSTD + 0], -2.1, -0.30));
        const curStd1 = Math.exp(clamp(weights[OFF_LOGSTD + 1], -2.1, -0.30));
        const curStd2 = Math.exp(clamp(weights[OFF_LOGSTD + 2], -2.3, -0.45));
        const cInvVar0 = 1 / (curStd0 * curStd0);
        const cInvVar1 = 1 / (curStd1 * curStd1);
        const cInvVar2 = 1 / (curStd2 * curStd2);
        const cLogStdMove = Math.log(curStd0) + Math.log(curStd1);
        const cLogStdAim = Math.log(curStd2);

        for (let bi = bStart; bi < bEnd; bi++) {
          const t = sampleIndices[bi];
          const fOff = t * INPUT_DIM;
          const aOff = t * ACT_DIM;

          // Forward with algebraic softsign activations
          for (let j = 0; j < H1_DIM; j++) {
            let sum = weights[OFF_B1 + j];
            const wIdx = OFF_W1 + j * INPUT_DIM;
            for (let i = 0; i < INPUT_DIM; i++) sum += weights[wIdx + i] * trajFeat[fOff + i];
            h1Buf[j] = sum / (1 + (sum < 0 ? -sum : sum));
          }
          for (let j = 0; j < H2_DIM; j++) {
            let sum = weights[OFF_B2 + j];
            const wIdx = OFF_W2 + j * H1_DIM;
            for (let i = 0; i < H1_DIM; i++) sum += weights[wIdx + i] * h1Buf[i];
            const sy = sum / (1 + (sum < 0 ? -sum : sum));
            preH2Buf[j] = sy;
            h2Buf[j] = sy + 0.35 * h1Buf[j];
          }
          for (let j = 0; j < ACT_DIM; j++) {
            let sum = weights[OFF_BP + j];
            const wIdx = OFF_WP + j * H2_DIM;
            for (let i = 0; i < H2_DIM; i++) sum += weights[wIdx + i] * h2Buf[i];
            piBuf[j] = sum;
          }
          for (let j = 0; j < VAL_DIM; j++) {
            let sum = weights[OFF_BV + j];
            const wIdx = OFF_WV + j * H2_DIM;
            for (let i = 0; i < H2_DIM; i++) sum += weights[wIdx + i] * h2Buf[i];
            vBuf[j] = sum;
          }

          const m0 = Math.tanh(piBuf[0]);
          const m1 = Math.tanh(piBuf[1]);
          const m2 = Math.tanh(piBuf[2]);
          const pShoot = sigmoid(piBuf[3]);
          const pTackle = sigmoid(piBuf[4]);

          const a0 = trajAct[aOff + 0];
          const a1 = trajAct[aOff + 1];
          const a2 = trajAct[aOff + 2];
          const aShoot = trajAct[aOff + 3];
          const aTackle = trajAct[aOff + 4];
          const cShoot = trajCanShoot[t];
          const cTackle = trajCanTackle[t];

          const d0 = a0 - m0;
          const d1 = a1 - m1;
          const d2 = a2 - m2;

          const newLogpM = -0.5 * (d0 * d0 * cInvVar0 + d1 * d1 * cInvVar1) - cLogStdMove;
          const newLogpA = -0.5 * (d2 * d2 * cInvVar2) - cLogStdAim;
          const newLogpS = cShoot ? Math.log(aShoot ? pShoot : 1 - pShoot) : 0;
          const newLogpK = cTackle ? Math.log(aTackle ? pTackle : 1 - pTackle) : 0;

          const ratioM = Math.exp(clamp(newLogpM - trajOldLogpMove[t], -4, 4));
          const advM = trajAdvMove[t];
          const clipM = (advM > 0 && ratioM > 1 + clipEps) || (advM < 0 && ratioM < 1 - clipEps);
          const coefM = clipM ? 0 : -ratioM * advM * invB;

          const ratioA = Math.exp(clamp(newLogpA - trajOldLogpAim[t], -4, 4));
          const advA = trajAdvAim[t];
          const clipA = (advA > 0 && ratioA > 1 + clipEps) || (advA < 0 && ratioA < 1 - clipEps);
          const coefA = clipA ? 0 : -ratioA * advA * invB;

          const ratioS = cShoot ? Math.exp(clamp(newLogpS - trajOldLogpShoot[t], -4, 4)) : 1;
          const advS = trajAdvShoot[t];
          const clipS = !cShoot || (advS > 0 && ratioS > 1 + clipEps) || (advS < 0 && ratioS < 1 - clipEps);
          const coefS = clipS ? 0 : -ratioS * advS * invB;

          const ratioK = cTackle ? Math.exp(clamp(newLogpK - trajOldLogpTackle[t], -4, 4)) : 1;
          const advK = trajAdvTackle[t];
          const clipK = !cTackle || (advK > 0 && ratioK > 1 + clipEps) || (advK < 0 && ratioK < 1 - clipEps);
          const coefK = clipK ? 0 : -ratioK * advK * invB;

          const klStep = (ratioM - 1 - Math.log(ratioM)) + (ratioA - 1 - Math.log(ratioA));
          epochKlSum += klStep;
          epochKlCount++;

          const reg = 0.0012 * invB;
          dPiBuf[0] = coefM * (d0 * cInvVar0) * (1 - m0 * m0) + reg * piBuf[0];
          dPiBuf[1] = coefM * (d1 * cInvVar1) * (1 - m1 * m1) + reg * piBuf[1];
          dPiBuf[2] = coefA * (d2 * cInvVar2) * (1 - m2 * m2) + reg * piBuf[2];

          const entShoot = pShoot * (1 - pShoot) * Math.log(pShoot / (1 - pShoot));
          dPiBuf[3] = (cShoot ? coefS * (aShoot - pShoot) : 0) + entCoef * invB * entShoot;

          const entTackle = pTackle * (1 - pTackle) * Math.log(pTackle / (1 - pTackle));
          dPiBuf[4] = (cTackle ? coefK * (aTackle - pTackle) : 0) + entCoef * invB * entTackle;

          grad[OFF_LOGSTD + 0] += coefM * (d0 * d0 * cInvVar0 - 1) - entCoef * invB;
          grad[OFF_LOGSTD + 1] += coefM * (d1 * d1 * cInvVar1 - 1) - entCoef * invB;
          grad[OFF_LOGSTD + 2] += coefA * (d2 * d2 * cInvVar2 - 1) - entCoef * invB;

          const errVM = clamp(vBuf[0] - trajRetMove[t], -3.5, 3.5);
          const errVA = clamp(vBuf[1] - trajRetAim[t], -3.5, 3.5);
          const errVS = clamp(vBuf[2] - trajRetShoot[t], -3.5, 3.5);
          const errVK = clamp(vBuf[3] - trajRetTackle[t], -3.5, 3.5);
          dVBuf[0] = valCoef * invB * errVM;
          dVBuf[1] = valCoef * invB * errVA;
          dVBuf[2] = valCoef * invB * errVS;
          dVBuf[3] = valCoef * invB * errVK;

          const surrM = Math.min(ratioM * advM, clamp(ratioM, 1 - clipEps, 1 + clipEps) * advM);
          const surrA = Math.min(ratioA * advA, clamp(ratioA, 1 - clipEps, 1 + clipEps) * advA);
          const surrS = cShoot ? Math.min(ratioS * advS, clamp(ratioS, 1 - clipEps, 1 + clipEps) * advS) : 0;
          const surrK = cTackle ? Math.min(ratioK * advK, clamp(ratioK, 1 - clipEps, 1 + clipEps) * advK) : 0;
          totalLoss += (-surrM - surrA - surrS - surrK + 0.5 * valCoef * (errVM * errVM + errVA * errVA + errVS * errVS + errVK * errVK));
          lossCount++;

          dh2Buf.fill(0);
          for (let j = 0; j < ACT_DIM; j++) {
            const g = dPiBuf[j];
            if (g === 0) continue;
            grad[OFF_BP + j] += g;
            const wIdx = OFF_WP + j * H2_DIM;
            for (let i = 0; i < H2_DIM; i++) {
              grad[wIdx + i] += g * h2Buf[i];
              dh2Buf[i] += g * weights[wIdx + i];
            }
          }
          for (let j = 0; j < VAL_DIM; j++) {
            const g = dVBuf[j];
            grad[OFF_BV + j] += g;
            const wIdx = OFF_WV + j * H2_DIM;
            for (let i = 0; i < H2_DIM; i++) {
              grad[wIdx + i] += g * h2Buf[i];
              dh2Buf[i] += g * weights[wIdx + i];
            }
          }

          // Backprop through softsign layer 2: d(softsign)/dx = (1 - |y|)^2
          dh1Buf.fill(0);
          for (let j = 0; j < H2_DIM; j++) {
            const dh = dh2Buf[j];
            dh1Buf[j] += 0.35 * dh;
            const sy = preH2Buf[j];
            const om = 1 - (sy < 0 ? -sy : sy);
            const dz2 = dh * om * om;
            grad[OFF_B2 + j] += dz2;
            const wIdx = OFF_W2 + j * H1_DIM;
            for (let i = 0; i < H1_DIM; i++) {
              grad[wIdx + i] += dz2 * h1Buf[i];
              dh1Buf[i] += dz2 * weights[wIdx + i];
            }
          }

          // Backprop through softsign layer 1
          for (let j = 0; j < H1_DIM; j++) {
            const h1 = h1Buf[j];
            const om = 1 - (h1 < 0 ? -h1 : h1);
            const dz1 = dh1Buf[j] * om * om;
            grad[OFF_B1 + j] += dz1;
            const wIdx = OFF_W1 + j * INPUT_DIM;
            for (let i = 0; i < INPUT_DIM; i++) {
              grad[wIdx + i] += dz1 * trajFeat[fOff + i];
            }
          }
        }

        let gNormSq = 0;
        for (let i = 0; i < PARAM_COUNT; i++) gNormSq += grad[i] * grad[i];
        const gNorm = Math.sqrt(gNormSq);
        const clipScale = gNorm > 0.75 ? 0.75 / gNorm : 1.0;

        adamStep++;
        const bc1 = 1 - Math.pow(beta1, adamStep);
        const bc2 = 1 - Math.pow(beta2, adamStep);
        const stepLr = lr * Math.sqrt(bc2) / bc1;

        for (let i = 0; i < PARAM_COUNT; i++) {
          const g = grad[i] * clipScale;
          const m = beta1 * adamM[i] + (1 - beta1) * g;
          const v = beta2 * adamV[i] + (1 - beta2) * g * g;
          adamM[i] = m;
          adamV[i] = v;
          weights[i] -= stepLr * m / (Math.sqrt(v) + 1e-8);
        }

        weights[OFF_LOGSTD + 0] = clamp(weights[OFF_LOGSTD + 0], -2.1, -0.30);
        weights[OFF_LOGSTD + 1] = clamp(weights[OFF_LOGSTD + 1], -2.1, -0.30);
        weights[OFF_LOGSTD + 2] = clamp(weights[OFF_LOGSTD + 2], -2.3, -0.45);
      }
      if (epochKlCount > 0 && epochKlSum / epochKlCount > 0.045) break;
    }

    episodesTrained++;

    const finalSelf = engine.tanks[selfId];
    const wonEpisode = engine.winner === selfId;
    if (episodesTrained >= 45 && episodesTrained % 30 === 0 && (wonEpisode || finalSelf.stats.damageDealt >= 60)) {
      const snap = new Float32Array(weights);
      if (snapshots.length >= MAX_SNAPSHOTS) snapshots.shift();
      snapshots.push(snap);
    }

    return {
      reward: Number.isFinite(totalShapedReward) ? totalShapedReward : 0,
      won: wonEpisode,
      loss: lossCount > 0 && Number.isFinite(totalLoss / lossCount) ? Math.abs(totalLoss / lossCount) : 0,
      damageDealt: finalSelf.stats.damageDealt,
      dodges: finalSelf.stats.dodges,
      tacklesHit: finalSelf.stats.tacklesHit
    };
  }

  function getMeta() {
    return {
      name: 'Neon Vanguard',
      architecture: '60 -> 44 -> 32 Residual MLP (Softsign) + 5-Action Policy / 4-Stream Critic',
      algorithm: 'Decomposed 4-Stream Clipped PPO + GAE + Self-Play League',
      paramCount: PARAM_COUNT,
      episodesTrained
    };
  }

  return {
    getMeta,
    resetWeights,
    resetMatch,
    act,
    trainEpisode
  };
}
