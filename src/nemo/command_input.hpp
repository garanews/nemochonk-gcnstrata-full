// A single fd buffer for both ASCII commands and binary visual records.
// Never poll behind stdio read-ahead: a queued C, X or V may already be here.
class CommandInput {
    int fd;
    char buf[65536];
    size_t pos=0,end=0;
    bool fill() {
        if(pos<end) return true;
        ssize_t n;
        do { n=::read(fd,buf,sizeof(buf)); } while(n<0 && errno==EINTR);
        if(n<0) throw std::runtime_error("command read failed");
        pos=0; end=n;
        return n!=0;
    }
public:
    explicit CommandInput(int input):fd(input) {}
    template<class Idle> bool line(std::string& out,Idle idle,int timeout=30000) {
        out.clear();
        for(;;) {
            if(pos==end) {
                pollfd input{fd,POLLIN,0};
                int rc=::poll(&input,1,timeout);
                if(rc==0) {idle(); continue;}
                if(rc<0 && errno==EINTR) continue;
                if(rc<0) throw std::runtime_error("command poll failed");
                if(!fill()) return !out.empty();
            }
            auto nl=std::find(buf+pos,buf+end,'\n');
            out.append(buf+pos,nl);
            pos=nl-buf;
            if(pos<end) {++pos; return true;}
        }
    }
    bool read(char* dst,size_t count) {
        while(count) {
            if(!fill()) return false;
            size_t n=std::min(count,end-pos);
            std::memcpy(dst,buf+pos,n);
            dst+=n; pos+=n; count-=n;
        }
        return true;
    }
};
