\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{preprint}[2026/12/22 neutral preprint layout]
\RequirePackage{fix-cm}
\LoadClass[10pt,twoside]{article}
\RequirePackage[paperwidth=155mm,paperheight=235mm,textwidth=119mm,
  textheight=192mm,centering,headheight=12pt,headsep=9pt]{geometry}
\RequirePackage{amsmath,amssymb,amsthm}
\RequirePackage[T1]{fontenc}
\RequirePackage{tgtermes,newtxmath}
\renewcommand{\ttdefault}{lmtt}
\RequirePackage[scale=.86]{tgheros}
\RequirePackage[font=footnotesize,labelfont={sf,bf},labelsep=quad,
  singlelinecheck=false,skip=5pt]{caption}
\captionsetup[figure]{name=Fig.}
\captionsetup[table]{position=top}
\newcommand{\titlebreak}{\newline}
\newcommand{\kwsep}{\nobreak\hspace{.32em}\textperiodcentered\hskip .32em plus .12em minus .04em\relax}
\RequirePackage{microtype}
\RequirePackage{fancyhdr}
\RequirePackage[hidelinks]{hyperref}
\RequirePackage[capitalize,nameinlink]{cleveref}
\newcommand{\@shortheadtitle}{}\newcommand{\@shortheadauthor}{}
\newcommand{\headers}[2]{\renewcommand{\@shortheadtitle}{#1}\renewcommand{\@shortheadauthor}{#2}}
\newcommand{\@versionline}{}\newcommand{\versionline}[1]{\renewcommand{\@versionline}{#1}}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0.4pt}
\fancyhead[LO]{\footnotesize\sffamily\@shortheadtitle}
\fancyhead[RE]{\footnotesize\sffamily\@shortheadauthor}
\fancyhead[LE,RO]{\footnotesize\sffamily\thepage}
\renewcommand{\maketitle}{\par\begingroup\raggedright\sffamily
  {\small\@versionline\ifdefined\zenodoDOI\ifx\zenodoDOI\empty\else
    \hfill\href{https://doi.org/\zenodoDOI}{DOI \zenodoDOI}\fi\fi\par}\vskip .45em\hrule height .65pt\vskip 2.9em
  {\fontsize{13}{16}\selectfont\bfseries\@title\par}\vskip 1.5em
  {\large\bfseries\let\and\unskip\@author\par}\vskip 2em\endgroup
  \thispagestyle{empty}}
\renewcommand\section{\@startsection{section}{1}{\z@}{-3.4ex plus -1ex minus -.2ex}{1.7ex}{\normalfont\large\sffamily\bfseries}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-2.8ex plus -1ex minus -.2ex}{1.1ex}{\normalfont\sffamily\bfseries}}
\renewcommand\paragraph{\@startsection{paragraph}{4}{\z@}{1.8ex plus .5ex}{-.6em}{\normalfont\itshape}}
\renewenvironment{abstract}{\noindent\textsf{\textbf{Abstract}}\par\nobreak\noindent\ignorespaces}{\par\medskip}
\newenvironment{keywords}{\raggedright\noindent\textsf{\textbf{Keywords}}\enspace}{\par\medskip}
\newenvironment{MSCcodes}{\noindent\textsf{\textbf{Mathematics Subject Classification (2020)}}\enspace}{\par}
\newtheoremstyle{pthm}{8pt}{8pt}{\itshape}{}{\sffamily\bfseries}{}{.65em}{}
\newtheoremstyle{prem}{8pt}{8pt}{\normalfont}{}{\sffamily\bfseries}{}{.65em}{}
\theoremstyle{pthm}
\newtheorem{theorem}{Theorem}[section]
\newtheorem{lemma}[theorem]{Lemma}
\newtheorem{corollary}[theorem]{Corollary}
\newtheorem{proposition}[theorem]{Proposition}
\theoremstyle{prem}
\newtheorem{definition}[theorem]{Definition}
\newcommand{\newpaperthm}[2]{\theoremstyle{pthm}\newtheorem{#1}[theorem]{#2}}
\newcommand{\newpaperremark}[2]{\theoremstyle{prem}\newtheorem{#1}[theorem]{#2}}
\numberwithin{equation}{section}
\setlength{\emergencystretch}{1.5em}
\setlength{\parindent}{1.2em}
\setlength{\bibindent}{1.2em}
\AtBeginEnvironment{thebibliography}{\footnotesize}
\AtBeginDocument{\setlength{\abovedisplayskip}{8pt plus 2pt minus 3pt}
  \setlength{\belowdisplayskip}{8pt plus 2pt minus 3pt}}
\widowpenalty=5000
\clubpenalty=5000
\raggedbottom
