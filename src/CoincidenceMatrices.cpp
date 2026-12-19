#include "tao/CoincidenceMatrices.hpp"
#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tao {
namespace {
std::size_t flow(double value,std::size_t bins,double maximum) {
    return static_cast<std::size_t>(input_bin(value,bins,maximum)+1);
}
TDirectory& folder(TFile& file,const char* name) {
    auto* directory=file.GetDirectory(name);
    if(!directory) directory=file.mkdir(name);
    if(!directory) throw std::runtime_error("matrix directory creation failed");
    return *directory;
}
void put(TDirectory& directory,TH1& hist) {
    directory.cd();
    if(hist.Write()<=0) throw std::runtime_error("matrix histogram persistence failed");
}
}
void CoincidenceMatrices::Moments::add(std::size_t cell,double weight) {
    if(!std::isfinite(weight) || weight<0 || !std::isfinite(weight*weight))
        throw std::invalid_argument("invalid matrix weight");
    ++count.at(cell);w.at(cell)+=weight;w2.at(cell)+=weight*weight;
}
CoincidenceMatrices::CoincidenceMatrices() {
    samples_.reserve(1000000);
}
void CoincidenceMatrices::add(const CoincidenceEvent& e) {
    const auto x=flow(e.X,bins,12),y=flow(e.PromptDepositLS,bins,12);
    generated_.add(x,e.Weight); cutflow_.add(0,e.Weight);
    status_.add(static_cast<std::size_t>(e.Status),e.Weight);
    if(e.HasCapture) {
        time_.add(flow(e.CaptureTimeNS/1000,200,200),e.Weight);
        distance_.add(flow(e.DeltaRMM,100,1000),e.Weight);
        delayed_.add(flow(e.DelayedDepositLS,240,12),e.Weight);
    }
    if(!e.InFV800) return;
    std::uint8_t flags=1U | (e.InFV650?2U:0U);
    radius_pre_.add(flow(e.Radius,80,800),e.Weight);
    radius_fine_pre_.add(flow(e.Radius,800,800),e.Weight);
    cutflow_.add(1,e.Weight);
    if(e.HasCapture) {
        cutflow_.add(2,e.Weight);
        if(e.PassTime) {
            cutflow_.add(3,e.Weight);
            if(e.PassDistance) {
                cutflow_.add(4,e.Weight);
                if(e.PassEnergy) {
                    cutflow_.add(5,e.Weight);
                    if(!e.PassAll) throw std::logic_error("cumulative coincidence cuts disagree with PassAll");
                    cutflow_.add(6,e.Weight);
                    flags|=4U;
                    radius_post_.add(flow(e.Radius,80,800),e.Weight);
                    radius_fine_post_.add(flow(e.Radius,800,800),e.Weight);
                }
            }
        }
    }
    samples_.push_back(Sample{static_cast<std::uint16_t>(x),static_cast<std::uint16_t>(y),flags,e.Weight});
}
void CoincidenceMatrices::write(TFile& file) const {
    const auto one=[&](const char* directory,const std::string& name,const Moments& moments,
                       std::size_t n,double maximum,const char* axis) {
        for(int mode=0;mode<3;++mode) {
            const auto suffix=mode==0?"Count":mode==1?"SumW":"SumW2";
            auto hist=std::make_unique<TH1D>((std::string(suffix)+"_"+name).c_str(),name.c_str(),static_cast<int>(n),0,maximum);
            hist->SetDirectory(nullptr);hist->GetXaxis()->SetTitle(axis);
            for(std::size_t i=0;i<n+2;++i) {
                const auto value=mode==0?static_cast<double>(moments.count[i]):mode==1?moments.w[i]:moments.w2[i];
                hist->SetBinContent(static_cast<int>(i),value);
                if(mode==1) hist->SetBinError(static_cast<int>(i),std::sqrt(moments.w2[i]));
                else if(mode==2) hist->SetBinError(static_cast<int>(i),0);
            }
            put(folder(file,directory),*hist);
        }
    };
    struct StageSpec {
        const char* stage;
        const char* normalized_name;
        bool is_selected;
        std::uint8_t required_mask;
    };
    const StageSpec specs[]={
        {"Pre","Energy_leakage_FV800",false,1U},
        {"Selected","Energy_leakage_FV800",true,5U},
        {"Pre_FV650","Energy_leakage_FV650",false,3U},
        {"Selected_FV650","Energy_leakage_FV650",true,7U},
    };
    auto data=std::make_unique<Stage>();
    for(const auto& spec:specs) {
        std::fill(data->matrix.count.begin(),data->matrix.count.end(),0ULL);
        std::fill(data->matrix.w.begin(),data->matrix.w.end(),0.0);
        std::fill(data->matrix.w2.begin(),data->matrix.w2.end(),0.0);
        std::fill(data->row.count.begin(),data->row.count.end(),0ULL);
        std::fill(data->row.w.begin(),data->row.w.end(),0.0);
        std::fill(data->row.w2.begin(),data->row.w2.end(),0.0);
        for(const auto& sample:samples_) {
            if((sample.flags & spec.required_mask)==spec.required_mask) {
                const auto index=static_cast<std::size_t>(sample.x)*cells+sample.y;
                data->matrix.add(index,sample.weight);
                data->row.add(sample.x,sample.weight);
            }
        }
        const std::string stage=spec.stage;
        one("Denominators",stage,data->row,bins,12,"T_e+ + 2 m_e (MeV)");
        for(int mode=0;mode<4;++mode) {
            const auto name=mode==0?stage:mode==1?"SumW_"+stage:mode==2?"SumW2_"+stage:std::string(spec.normalized_name);
            auto hist=std::make_unique<TH2D>(name.c_str(),stage.c_str(),static_cast<int>(bins),0,12,static_cast<int>(bins),0,12);
            hist->SetDirectory(nullptr);
            hist->GetXaxis()->SetTitle("T_e+ + 2 m_e (MeV)");hist->GetYaxis()->SetTitle("Edep (MeV)");
            for(std::size_t x=0;x<cells;++x) for(std::size_t y=0;y<cells;++y) {
                const auto i=x*cells+y;
                double value=mode==0?static_cast<double>(data->matrix.count[i]):mode==1?data->matrix.w[i]:data->matrix.w2[i];
                if(mode==1) hist->SetBinError(hist->GetBin(static_cast<int>(x),static_cast<int>(y)),std::sqrt(data->matrix.w2[i]));
                else if(mode==2) hist->SetBinError(hist->GetBin(static_cast<int>(x),static_cast<int>(y)),0);
                if(mode==3) {
                    const auto row=data->row.w[x],row2=data->row.w2[x],w=data->matrix.w[i],w2=data->matrix.w2[i];
                    value=row>0?w/row:0;
                    const auto other=row2-w2;
                    if(other < -1e-10*std::max(1.0,row2)) throw std::logic_error("cell W2 exceeds row denominator");
                    const auto variance=row>0?((1-value)*(1-value)*w2+value*value*std::max(0.0,other))/row/row:0;
                    hist->SetBinError(hist->GetBin(static_cast<int>(x),static_cast<int>(y)),std::sqrt(variance));
                }
                hist->SetBinContent(static_cast<int>(x),static_cast<int>(y),value);
            }
            const char* directory=mode==0?"RawProposal":mode<3?"Weighted_Response":spec.is_selected?"Normalized":"Preselection";
            hist->SetEntries(static_cast<double>(std::accumulate(data->row.count.begin(),data->row.count.end(),std::uint64_t{})));
            put(folder(file,directory),*hist);
        }
    }
    data.reset();
    // Exact generated population is independent of the overlapping pre/post matrices.
    for(int mode=0;mode<3;++mode) {
        const char* name=mode==0?"Counts":mode==1?"SumW":"SumW2";
        auto hist=std::make_unique<TH1D>(name,name,static_cast<int>(bins),0,12);hist->SetDirectory(nullptr);
        hist->GetXaxis()->SetTitle("T_e+ + 2 m_e (MeV)");
        for(std::size_t i=0;i<cells;++i) hist->SetBinContent(static_cast<int>(i),mode==0?static_cast<double>(generated_.count[i]):mode==1?generated_.w[i]:generated_.w2[i]);
        put(folder(file,"Generated"),*hist);
    }
    const auto small=[&](const char* name,const Moments& m,std::size_t n,double maximum,const char* axis,bool ordinary) {
        for(int mode=0;mode<3;++mode) {
            const auto suffix=mode==0?"Count":mode==1?"SumW":"SumW2";
            auto hist=std::make_unique<TH1D>((std::string(name)+"_"+suffix).c_str(),name,static_cast<int>(n),0,maximum);hist->SetDirectory(nullptr);hist->GetXaxis()->SetTitle(axis);
            for(std::size_t i=0;i<m.count.size();++i) hist->SetBinContent(static_cast<int>(ordinary?i+1:i),mode==0?static_cast<double>(m.count[i]):mode==1?m.w[i]:m.w2[i]);
            if(std::string(name)=="Cutflow") {
                const char* labels[]={"generated","pre","hasCapture","time","distance","energy","passall"};
                for(int i=0;i<7;++i) hist->GetXaxis()->SetBinLabel(i+1,labels[i]);
            }
            put(folder(file,"Diagnostic"),*hist);
        }
    };
    small("Cutflow",cutflow_,7,7,"Cumulative cut stage",true);
    small("Status",status_,5,5,"Capture status",true);
    small("CaptureTime",time_,200,200,"Capture time (us)",false);
    small("CaptureDistance",distance_,100,1000,"True separation (mm)",false);
    small("DelayedEnergy",delayed_,240,12,"Delayed LS deposition (MeV)",false);
    small("RadiusPre",radius_pre_,80,800,"Primary truth radius (mm)",false);
    small("RadiusSelected",radius_post_,80,800,"Primary truth radius (mm)",false);
    small("RadiusFinePre",radius_fine_pre_,800,800,"Primary truth radius (mm)",false);
    small("RadiusFineSelected",radius_fine_post_,800,800,"Primary truth radius (mm)",false);
    file.cd();
}
} // namespace tao
