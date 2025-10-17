// Calculates log-likelihood function and gradient values for mixed logit model
// Written by Marco Batarce, December 4, 2023

// This code is input to maxLik R command

#include <RcppArmadillo.h>
#include <omp.h>
#include <string>

//[[Rcpp::depends(RcppArmadillo)]]
//[[Rcpp::plugins(openmp)]]

using namespace Rcpp;
using namespace arma;


// mxl_prob_cpp(const vec& fpar, const vec& m_rpar, const vec& sd_rpar, const mat& fvars, const mat& rvars, const mat& epsilon, const mat& disp, const umat& mchoice)
// fpar    : vector con los parametros fijos del modelo logit
// m_rpar  : vector con la media de los parmatros aleatorios
// sd_rpar : vector con las desviaciones estandar de los parametros aleatorios
// fvars   : matriz de variables asociadas a los parametros fijos (NOBS x NALT*NFPAR)
// rvars   : matriz de variables asociadas a los parametros aleatorios (NOBS x NALT*NRPAR)
// epsilon : matriz de perturbaciones normales estandar de los parametros aleatorios (NOBS x NRPAR)
// disp    : matriz con la disponibilidad de alternativas (NOBS x NALT)
// mchoice : matriz con las elecciones (NOBS x NALT)

vec mxl_prob_cpp(const vec& fpar, const vec& m_rpar, const vec& sd_rpar, 
                 const mat& fvars, const mat& rvars, const mat& epsilon, const mat& disp, const umat& mchoice){
  int nalt  = disp.n_cols;
  int nobs  = disp.n_rows;
  int nfpar = fpar.n_elem;
  int nrpar = m_rpar.n_elem;
  mat y     = conv_to<mat>::from(mchoice);
  mat u(nobs, nalt, fill::zeros);
  mat v(nobs, nalt, fill::zeros);
  for(int i = 0; i < nfpar; i++ ){
    u +=  fpar(i) * fvars.cols( i*nalt , (i+1)*nalt-1);
   }
  for(int i = 0; i < nrpar; i++ ){
    u +=  m_rpar(i) * rvars.cols( i*nalt , (i+1)*nalt-1);
  }
  for(int i = 0; i < nrpar; i++ ){
    v = rvars.cols( i*nalt , (i+1)*nalt-1);
    v.each_col() %= epsilon.col(i);  //v = epsilon.col(i) % v.each_col();
    u +=  sd_rpar(i) * v;
  }
  mat expu  = exp(u % disp) % disp ;
  vec p     = sum(expu % y, 1) / sum(expu,1)  ;
  return p;
}

// [[Rcpp::export]]
NumericVector loglik_mxl( const vec& par, const int& nrep_rp, 
                          const mat& fvars, const mat& rvars, const mat& epsilon,
                          const mat& disp, const umat& mchoice, const int& nfixpar, const int& nrpar ){
  int nobs = disp.n_rows;
  vec fpar    = par.subvec(0, (nfixpar-1));
  vec m_rpar  = par.subvec(nfixpar, (nfixpar+nrpar-1));
  vec sd_rpar = par.subvec((nfixpar+nrpar), (nfixpar+2*nrpar-1));
  vec prob    = zeros<vec>(nobs);
  #pragma omp declare reduction( + : arma::colvec :  omp_out = omp_out + omp_in ) initializer (omp_priv(omp_orig))
  #pragma omp parallel for reduction( + : prob )  num_threads(16)
  for(int i = 0; i < nrep_rp; i++){
      mat aux_epsilon = epsilon.rows(i*nobs, (i+1)*nobs-1);
      prob += mxl_prob_cpp(fpar, m_rpar, sd_rpar, fvars,rvars, aux_epsilon, disp, mchoice);
  }
  return wrap(log(prob/nrep_rp));
}


// mxl_score_cpp calcula la derivada de la probabilidad en cada observacion para una realizacion de epsilon y de x_star
// mxl_score_cpp(const vec& fpar, const vec& m_rpar, const vec& sd_rpar, const mat& fvars, const mat& rvars, const mat& epsilon, const mat& disp, const umat& mchoice)
// fpar    : vector con los parametros fijos del modelo logit
// m_rpar  : vector con la media de los parmatros aleatorios
// sd_rpar : vector con las desviaciones estandar de los parametros aleatorios
// fvars   : matriz de variables asociadas a los parametros fijos (NOBS x NALT*NFPAR)
// rvars   : matriz de variables asociadas a los parametros aleatorios (NOBS x NALT*NRPAR)
// epsilon : matriz de perturbaciones normales estandar de los parametros aleatorios (NOBS x NRPAR)
// disp    : matriz con la disponibilidad de alternativas (NOBS x NALT)
// mchoice : matriz con las elecciones (NOBS x NALT)

mat mxl_score_cpp(const vec& fpar, const vec& m_rpar, const vec& sd_rpar, 
                  const mat& fvars, const mat& rvars, const mat& epsilon, const mat& disp, const umat& mchoice){
  int nalt  = disp.n_cols;
  int nobs  = disp.n_rows;
  int nfpar = fpar.n_elem;
  int nrpar = m_rpar.n_elem;
  int npar  = nfpar + 2*nrpar;
  mat y     = conv_to<mat>::from(mchoice);
  mat u(nobs, nalt, fill::zeros);
  mat v(nobs, nalt, fill::zeros);
  mat dloglik(nobs, npar, fill::zeros);
  mat vars  = join_rows(fvars,rvars);
  for(int i = 0; i < nfpar; i++ ){
    u +=  fpar(i) * fvars.cols( i*nalt , (i+1)*nalt-1);
  }
  for(int i = 0; i < nrpar; i++ ){
    u +=  m_rpar(i) * rvars.cols( i*nalt , (i+1)*nalt-1);
  }
  for(int i = 0; i < nrpar; i++ ){
    v = rvars.cols( i*nalt , (i+1)*nalt-1);
    v.each_col() %= epsilon.col(i);  //v = epsilon.col(i) % v.each_col();
    u +=  sd_rpar(i) * v;
    vars = join_rows(vars,v);
  }
  mat expu  = exp(u % disp) % disp ;
  mat p     = expu.each_col() / sum(expu,1)  ;
  mat x(nobs, nalt, fill::zeros);
  for(int i = 0; i < npar; i++ ){
    x = vars.cols( i*nalt , (i+1)*nalt-1);
    dloglik.col(i) =  sum( y %  (p % x -  p.each_col() % sum(p % x ,1) ) , 1);
  }
  vec prob  = sum(p % y, 1);
  return join_rows(prob,dloglik);
}

// [[Rcpp::export]]
NumericMatrix loglik_mxl_score(const vec& par, const int& nrep_rp, 
                                   const mat& fvars, const mat& rvars, const mat& epsilon,
                                   const mat& disp, const umat& mchoice, const int& nfixpar, const int& nrpar){
  int nobs = disp.n_rows;
  vec fpar    = par.subvec(0, (nfixpar-1));
  vec m_rpar  = par.subvec(nfixpar, (nfixpar+nrpar-1));
  vec sd_rpar = par.subvec((nfixpar+nrpar), (nfixpar+2*nrpar-1));
  int npar    = par.n_elem;
  mat gprob(nobs, (npar+1), fill::zeros);
#pragma omp declare reduction( + : arma::mat :  omp_out = omp_out + omp_in ) initializer (omp_priv(omp_orig)) 
#pragma omp parallel for reduction( + : gprob )  
  for(int i = 0; i < nrep_rp; i++){
    mat aux_epsilon = epsilon.rows(i*nobs, (i+1)*nobs-1);
    gprob += mxl_score_cpp(fpar, m_rpar, sd_rpar, fvars, rvars, aux_epsilon, disp, mchoice);
  }
  vec prob     = gprob.col(0)/nrep_rp;
  mat gradprob = gprob.cols(1,npar) ;
  gradprob     = (gradprob.each_col() / prob) /nrep_rp;
  return wrap(gradprob);
}

